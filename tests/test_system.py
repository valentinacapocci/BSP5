"""Integration and audio invariants; listening quality is evaluated separately."""
from pathlib import Path
from contextlib import closing
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import database
import analyzer
from importer import fingerprint,import_audio
from structure import local_tempo,vocal_regions,harmony
from transition_planner import choose,validate
from audio_engine import (SR,STEMS,source_at_output,tempo_prefix,transition_audio,
    render_pair,render_queue,envelopes)


def analysis(folder,name,bpm=120,duration=40):
    target=folder/name
    target.mkdir()
    t=np.arange(round(duration*SR))/SR
    stems={}
    for i,stem in enumerate(STEMS):
        signal=(.04*np.sin(2*np.pi*(110+i*110)*t)).astype(np.float32)
        if stem=='drums':
            signal*=((t%(60/bpm))<.025)
        if stem=='vocals':
            signal*=((t%8)>5)
        x=np.column_stack([signal,signal])
        sf.write(target/(stem+'.wav'),x,SR,subtype='FLOAT')
        stems[stem]=x
    sf.write(target/'audio.wav',sum(stems.values()),SR,subtype='FLOAT')
    beats=np.arange(.25,duration-.2,60/bpm).tolist()
    return dict(title=name,path=str(target/'audio.wav'),duration=duration,active_end=duration,
        fingerprint='fixture',beats=beats,downbeats=beats[::4],
        vocal_regions=[[5.,7.],[13.,15.],[21.,23.],[29.,31.]],
        boundaries=[{'time':28.25,'strength':.9},{'time':8.25,'strength':.8}],
        descriptors=[{'time':q,'chroma':[1.]+[0.]*11,'rms':.08} for q in beats[::4]],
        stems={s:str(target/(s+'.wav')) for s in STEMS},decoded=str(target/'audio.wav'))


class Rules(unittest.TestCase):
    def test_irregular_grid_lowers_reliability(self):
        bpm,confidence=local_tempo([0,.5,1,1.5,2,2.2,2.4,3,3.5,4],2,12)
        self.assertLess(confidence,.85)

    def test_silence_has_no_voice(self):
        self.assertEqual(vocal_regions(np.zeros((SR,2)),SR),[])

    def test_unknown_harmony(self):
        self.assertIsNone(harmony([0]*12,[1]*12))

    def test_tempo_curve_has_smooth_recovery(self):
        r,hold,recovery=1.08,4,8
        dt=1e-4
        for t,wanted in [(0,r),(hold,r),(hold+recovery,1),(20,1)]:
            left=max(0,t-dt)
            derivative=(source_at_output(t+dt,r,hold,recovery)-source_at_output(left,r,hold,recovery))/(t+dt-left)
            self.assertAlmostEqual(float(derivative),wanted,places=4)

    def test_normal_speed_is_unchanged(self):
        x=np.random.default_rng(1).normal(0,.1,(SR,2)).astype(np.float32)
        y,end=tempo_prefix(x,1,1,0)
        np.testing.assert_array_equal(x,y)
        self.assertEqual(end,0)

    def test_tempo_prefix_preserves_pitch_and_original_tail(self):
        t=np.arange(SR*8)/SR
        x=np.column_stack([.1*np.sin(2*np.pi*440*t),.1*np.sin(2*np.pi*660*t)]).astype(np.float32)
        y,end=tempo_prefix(x,1.08,1,2)
        consumed=round(float(source_at_output(3,1.08,1,2))*SR)
        np.testing.assert_array_equal(y[round(3*SR):],x[consumed:])
        for channel,frequency in enumerate((440,660)):
            clip=y[round(1.2*SR):round(2.2*SR),channel]
            frequencies=np.fft.rfftfreq(len(clip),1/SR)
            measured=frequencies[np.argmax(abs(np.fft.rfft(clip*np.hanning(len(clip)))))]
            self.assertLess(abs(measured-frequency),3)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.folder=Path(cls.temp.name)
        cls.a=analysis(cls.folder,'a')
        cls.b=analysis(cls.folder,'b',122)
        cls.c=analysis(cls.folder,'c',100)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_matching_pair_and_bounds(self):
        p=choose(self.a,self.b,28,8)
        self.assertEqual(p['strategy'],'beat_blend')
        self.assertTrue(.88<=p['rate']<=1.12)
        validate(p,self.a,self.b)

    def test_unmatched_pair_uses_instrument_overlap(self):
        p=choose(self.a,self.c,28,8)
        self.assertEqual(p['strategy'],'stem_handover')
        self.assertGreater(p['overlap'],1)
        ga,gb=envelopes(p,round((p['overlap']+.5)*SR),p['overlap'])
        self.assertTrue(np.any((ga['other']>.1)&(gb['other']>.1)))
        self.assertTrue(np.all((ga['drums']*gb['drums'])[:round((p['overlap']-.03)*SR)]==0))

    def test_loop_creates_mix_space_and_recovers(self):
        b=dict(self.b,vocal_regions=[[3.,4.],[8.,10.]])
        p=choose(self.a,b,28,2.2,bars=2)
        # If a clean intro bar is available, the loop must retain source timing.
        self.assertGreater(p['loop_seconds'],0)
        mixed,actual=transition_audio(self.a,b,p)
        self.assertTrue(np.isfinite(mixed).all())
        source=sf.read(b['decoded'],dtype='float32',always_2d=True)[0]
        last=round(actual['b_consumed_seconds']*SR)
        np.testing.assert_allclose(mixed[-SR//2:],source[last-SR//2:last],atol=3e-5)

    def test_forced_blend_rejects_large_rate(self):
        with self.assertRaises(ValueError):
            choose(self.a,self.c,28,8,style='blend')

    def test_nonfinite_cue_rejected(self):
        with self.assertRaises(ValueError):
            choose(self.a,self.b,float('nan'))

    def test_invalid_plan_rejected(self):
        p=choose(self.a,self.b,28,8)
        p['rate']=2
        with self.assertRaises(ValueError):
            validate(p,self.a,self.b)

    def test_render_preview_and_baseline(self):
        p=choose(self.a,self.b,28,8)
        adaptive,baseline,actual=render_pair(self.a,self.b,p,self.folder/'preview',lambda _:None)
        for name in (adaptive,baseline):
            x,sr=sf.read(name,always_2d=True)
            self.assertEqual(sr,SR)
            self.assertEqual(x.shape[1],2)
            self.assertTrue(np.isfinite(x).all())
            self.assertLessEqual(np.max(abs(x)),.971)
        self.assertGreater(actual['b_consumed_seconds'],p['b_cue'])
        self.assertTrue(Path(adaptive).with_name('plan.json').exists())

    def test_temporary_mix_recovers_exact_source(self):
        p=choose(self.a,self.b,28,8)
        mixed,actual=transition_audio(self.a,self.b,p)
        source=sf.read(self.b['decoded'],dtype='float32',always_2d=True)[0]
        last=round(actual['b_consumed_seconds']*SR)
        np.testing.assert_allclose(mixed[-SR//2:],source[last-SR//2:last],atol=3e-5)

    def test_queue_preserves_order(self):
        path=render_queue([self.a,self.b,self.c],self.folder/'queue.wav',lambda _:None)
        metadata=json.loads(Path(path).with_suffix('.json').read_text())
        self.assertEqual([(p['a_title'],p['b_title']) for p in metadata['transitions']],[('a','b'),('b','c')])
        self.assertGreater(sf.info(path).duration,40)
        self.assertLessEqual(sf.info(path).duration,120)

    def test_missing_beats_fallback_overlaps(self):
        a=dict(self.a,beats=[],downbeats=[])
        p=choose(a,self.b)
        self.assertEqual(p['strategy'],'crossfade')
        self.assertGreater(p['overlap'],0)

    def test_reversed_model_grid_is_rejected(self):
        audio=sf.read(self.a['decoded'],dtype='float32',always_2d=True)[0]
        with self.assertRaisesRegex(ValueError,'Downbeats must be a subset'):
            analyzer.finish_analysis(self.a,audio,SR,Path(self.a['decoded']).parent,
                {'beats':self.a['downbeats'],'downbeats':self.a['beats']},report=lambda _:None)

    def test_cached_analysis_skips_model_and_decode(self):
        folder=self.folder/'cache-test'
        cache=folder/'cache'
        track=dict(id=1,path=self.a['path'],title='a',fingerprint=fingerprint(self.a['path']))
        with patch.multiple(database,DATA=folder,CACHE=cache,OUTPUT=folder/'output',DB=folder/'music.db'), patch.object(analyzer,'CACHE',cache):
            database.initialise()
            database.put_track(track['path'],'a',track['fingerprint'],40)
            destination=cache/f"{track['fingerprint'][:24]}-v{analyzer.VERSION}"
            destination.mkdir()
            (destination/'analysis.json').write_text(json.dumps(self.a))
            with patch.object(analyzer,'decode',side_effect=AssertionError('Should not decode cached audio')):
                result=analyzer.prepare(track,lambda _:None)
            self.assertEqual(result['title'],'a')
            self.assertIsNotNone(database.tracks()[0]['analysis'])

    def test_import_hash_and_windows_connection_cleanup(self):
        folder=self.folder/'database'
        with patch.multiple(database,DATA=folder,CACHE=folder/'cache',OUTPUT=folder/'output',DB=folder/'music.db'):
            ids=import_audio([self.a['path']],lambda _:None)
            self.assertEqual(len(database.tracks()),1)
            self.assertEqual(ids,import_audio([self.a['path']],lambda _:None))
            database.save_analysis(ids[0],{'test':True})
            self.assertIsNotNone(database.tracks()[0]['analysis'])
            database.rate('a-b','adaptive',4,'test')
            with closing(sqlite3.connect(database.DB)) as con:
                self.assertEqual(con.execute('SELECT COUNT(*) FROM ratings').fetchone()[0],1)
            # Rename needs closed handles on Windows.
            database.DB.rename(folder/'renamed.db')


if __name__=='__main__':
    unittest.main()
