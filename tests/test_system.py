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
from transition_planner import choose, shared_rates, tempo_rules, validate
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
        cls.far=analysis(cls.folder,'far',90)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_matching_pair_and_bounds(self):
        p=choose(self.a,self.b,28,8)
        self.assertEqual(p['strategy'],'beat_blend')
        self.assertTrue(.88<=p['rate']<=1.12)
        validate(p,self.a,self.b)

    def test_unmatched_pair_uses_instrument_overlap(self):
        # Isolate the tempo mismatch. Known compatible keys permit pitched overlap.
        key=dict(tonic=0,mode='major',confidence=1.0)
        a=dict(self.a,descriptors=[dict(item,key=key) for item in self.a['descriptors']])
        b=dict(self.far,descriptors=[dict(item,key=key) for item in self.far['descriptors']])
        p=choose(a,b,28,8)
        self.assertEqual(p['strategy'],'stem_handover')
        self.assertTrue(p['melodic_overlap'])
        self.assertGreater(p['overlap'],1)
        ga,gb=envelopes(p,round((p['overlap']+.5)*SR),p['overlap'])
        self.assertTrue(np.any((ga['other']>.1)&(gb['other']>.1)))
        drum_product=ga['drums']*gb['drums']
        exchange_start=math.ceil((p['overlap']-.05)*SR)
        arrival=math.ceil(p['overlap']*SR)
        self.assertTrue(np.all(drum_product[:exchange_start]==0))
        self.assertTrue(np.all(drum_product[arrival:]==0))
        self.assertAlmostEqual(drum_product[round((p['overlap']-.025)*SR)],.25,places=5)

    def test_unmatched_pair_with_unknown_keys_limits_pitched_overlap(self):
        p=choose(self.a,self.far,28,8)
        self.assertEqual(p['strategy'],'stem_handover')
        self.assertFalse(p['melodic_overlap'])
        ga,gb=envelopes(p,round((p['overlap']+.5)*SR),p['overlap'])
        self.assertFalse(np.any((ga['other']>.1)&(gb['other']>.1)))

    def test_loop_creates_mix_space_and_recovers(self):
        b=dict(self.b,vocal_regions=[[3.,4.],[8.,10.]])
        p=choose(self.a,b,28,2.2,bars=2)
        # A short natural intro can rank first. Keep the protected loop as a render alternative.
        p = next(candidate for candidate in (p, *p['alternatives']) if candidate['loop_seconds'] > 0)
        mixed,actual=transition_audio(self.a,b,p)
        self.assertTrue(np.isfinite(mixed).all())
        source=sf.read(b['decoded'],dtype='float32',always_2d=True)[0]
        last=round(actual['b_consumed_seconds']*SR)
        np.testing.assert_allclose(mixed[-SR//2:],source[last-SR//2:last],atol=3e-5)

    def test_incoming_vocal_pickup_keeps_its_detected_start(self):
        b=dict(self.b,vocal_regions=[[3.,4.],[8.,10.]])
        p=choose(self.a,b,28,2.2,bars=2)
        self.assertEqual(p['vocal_b_entry_source'],3.)
        self.assertLessEqual(p['b_start'],3.)
        self.assertFalse(any(left < p['b_start'] < right for left,right in b['vocal_regions']))
        self.assertLessEqual(p['vocal_a_end_seconds'],p['vocal_b_entry_seconds'])

    def test_forced_blend_rejects_large_rate(self):
        with self.assertRaises(ValueError):
            choose(self.a,self.far,28,8,style='blend')

    def test_forced_blend_rejects_unreliable_local_grid(self):
        a=dict(self.a,beats=[])
        with self.assertRaises(ValueError):
            choose(a,self.b,28,8,style='blend')

    def test_moderate_tempo_gap_is_shared_between_tracks(self):
        p=choose(self.a,self.c,28,8,style='blend')
        self.assertEqual(p['strategy'],'beat_blend')
        self.assertAlmostEqual(p['a_tempo_rate'],106/120)
        self.assertAlmostEqual(p['rate'],106/100)

    def test_tempo_bias_in_both_directions_and_at_stretch_limit(self):
        for first, second, expected in ((100, 110, 107), (110, 100, 103), (100, 125, 112)):
            with self.subTest(first=first, second=second):
                a_rate, b_rate = shared_rates(second / first)
                self.assertAlmostEqual(first * a_rate, expected)
                self.assertAlmostEqual(second * b_rate, expected)
                self.assertTrue(all(0.88 <= rate <= 1.12 for rate in (a_rate, b_rate)))
        self.assertIsNone(shared_rates(1.30))
        self.assertEqual(tempo_rules(100, 130, 1, 'auto')[0], 'stem_handover')

    def test_half_and_double_time_use_sustained_beat_and_accent_alignment(self):
        def grid(track, bpm):
            beats = np.arange(.25, 39, 60/bpm).tolist()
            return dict(track, beats=beats, downbeats=beats[::4], vocal_regions=[])

        for first, second, factor in ((120, 60, 2), (60, 120, .5)):
            with self.subTest(factor=factor):
                p = choose(grid(self.a, first), grid(self.b, second), 28, 9, style='blend')
                self.assertEqual(p['tempo_interpretation'], factor)
                self.assertTrue(p['beat_alignment']['sustained'])
                self.assertAlmostEqual(p['a_tempo_rate'], 1)
                self.assertAlmostEqual(p['rate'], 1)

    def test_supported_arrival_selects_long_staged_introduction(self):
        from audio_engine import mix_frequency_owned

        key = dict(tonic=0, mode='major', confidence=1.0)
        groove = [1.0, *([0.0] * 15)]
        descriptors = [dict(d, key=key, groove=groove) for d in self.a['descriptors']]
        a = dict(self.a, descriptors=descriptors, vocal_regions=[[25, 28.8]])
        b = dict(self.a, descriptors=descriptors, vocal_regions=[],
                 boundaries=[dict(time=16.25, strength=1.0)],
                 drops=[dict(time=16.25, strength=1.0)])
        p = choose(a, b, 36.25, 16.25)
        self.assertEqual(p['arrival_type'], 'estimated_drop')
        self.assertEqual(p['b_cue'], 16.25)
        self.assertGreaterEqual(p['intro_bars'], 4)
        self.assertLess(p['b_start'], p['b_cue'])
        self.assertEqual(p['vocal_a_end_source'], 28.8)
        self.assertTrue(p['beat_alignment']['sustained'])
        with patch('audio_engine.mix_frequency_owned', wraps=mix_frequency_owned) as mix:
            _, actual = transition_audio(a, b, p)
        _, _, outgoing, incoming, _, _, _ = mix.call_args.args
        arrival = round(p['overlap'] * SR)
        introduction = actual['introduction']['layers']['other']
        established = round((introduction['established_seconds'] + .25) * SR)
        self.assertGreater(incoming['other'][established], .40)
        self.assertGreaterEqual(introduction['shared_audible_seconds'], .5)
        self.assertEqual(incoming['bass'][established], 0)
        self.assertEqual(outgoing['bass'][established], 1)
        self.assertTrue(all(incoming[stem][arrival + 1] == 1 for stem in STEMS))
        self.assertTrue(all(outgoing[stem][arrival + 1] == 0 for stem in STEMS))
        self.assertLessEqual(actual['quality_checks']['longest_energy_hole_seconds'], .4)

    def test_supported_arrival_outranks_closer_arbitrary_downbeats(self):
        a = dict(self.a, vocal_regions=[])
        b = dict(self.a, vocal_regions=[], boundaries=[dict(time=8.25, strength=1.0)],
                 drops=[dict(time=8.25, strength=0.95)])
        plan = choose(a, b, near_a=36)
        self.assertEqual(plan['b_cue'], 8.25)
        self.assertEqual(plan['arrival_type'], 'estimated_drop')
        alternate = next(candidate for candidate in plan['alternatives']
                         if candidate['arrival_type'] == 'original_opening')
        self.assertLess(plan['score'], alternate['score'])

    def test_cutting_a_second_outgoing_phrase_is_rejected(self):
        a = dict(self.a, vocal_regions=[[18, 21], [24, 37]])
        b = dict(self.b, vocal_regions=[[.25, 35]])
        with self.assertRaisesRegex(ValueError, 'vocal-cut'):
            choose(a, b, 28, 6)

    def test_original_opening_starts_at_zero_and_keeps_exact_tail(self):
        a = dict(self.a, vocal_regions=[])
        b = dict(self.b, vocal_regions=[[0, 2]])
        p = choose(a, b, 36, 0)
        self.assertEqual((p['arrival_type'], p['b_start'], p['b_cue']), ('original_opening', 0, 0))
        self.assertEqual(p['b_delay_seconds'], p['overlap'])
        mixed, actual = transition_audio(a, b, p)
        source = sf.read(b['decoded'], dtype='float32', always_2d=True)[0]
        last = round(actual['b_consumed_seconds']*SR)
        np.testing.assert_allclose(mixed[-SR//2:], source[last-SR//2:last], atol=3e-5)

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
            current_analysis=dict(self.a,version=analyzer.VERSION,feature_version=analyzer.FEATURE_VERSION,
                                  fingerprint=track['fingerprint'])
            (destination/'analysis.json').write_text(json.dumps(current_analysis),encoding='utf-8')
            with patch.object(analyzer,'decode',side_effect=AssertionError('Should not decode cached audio')):
                result=analyzer.prepare(track,lambda _:None)
            self.assertEqual(result['title'],'a')
            self.assertIsNotNone(database.tracks()[0]['analysis'])

    def test_partial_audio_assets_are_never_ready(self):
        folder = self.folder / 'partial-assets'
        cache = folder / 'cache'
        db = folder / 'music.db'
        with patch.multiple(database, DATA=folder, CACHE=cache, OUTPUT=folder/'output', DB=db), patch.object(analyzer, 'CACHE', cache):
            source = Path(self.a['decoded'])
            track_id = database.put_track(source, 'Song', fingerprint(source), 40)
            track = database.tracks()[0]
            destination = analyzer.cache_folder(track)
            destination.mkdir()

            def broken_decode(_source, staged):
                staged.write_bytes(b'incomplete')
                raise RuntimeError('decode interrupted')

            with patch.object(analyzer, 'decode', side_effect=broken_decode):
                with self.assertRaisesRegex(RuntimeError, 'decode interrupted'):
                    analyzer.prepare(track, lambda _: None)
            self.assertFalse((destination / 'audio.wav').exists())
            self.assertIsNone(analyzer.load_prepared(track))

            def broken_separation(_decoded, stage, _report, _checkpoint):
                stem_dir = stage / 'htdemucs' / 'audio'
                stem_dir.mkdir(parents=True)
                (stem_dir / 'drums.wav').write_bytes(b'incomplete')

            with patch.object(analyzer, 'separate', side_effect=broken_separation):
                with self.assertRaisesRegex(ValueError, 'incomplete audio'):
                    analyzer.prepare(track, lambda _: None)
            self.assertTrue((destination / 'audio.wav').is_file())
            self.assertFalse((destination / 'htdemucs' / 'audio').exists())
            self.assertIsNone(database.tracks()[0]['analysis'])

            valid = dict(self.a, version=analyzer.VERSION, feature_version=analyzer.FEATURE_VERSION,
                         fingerprint=track['fingerprint'])
            invalid_stem = folder / 'drums.wav'
            invalid_stem.write_bytes(Path(valid['stems']['drums']).read_bytes()[:8192])
            valid['stems'] = dict(valid['stems'], drums=str(invalid_stem))
            (destination / 'analysis.json').write_text(json.dumps(valid), encoding='utf-8')
            self.assertIsNone(analyzer.load_prepared(track))

    def test_import_hash_and_windows_connection_cleanup(self):
        folder=self.folder/'database'
        with patch.multiple(database,DATA=folder,CACHE=folder/'cache',OUTPUT=folder/'output',DB=folder/'music.db'):
            ids=import_audio([self.a['path']],lambda _:None)
            self.assertEqual(len(database.tracks()),1)
            self.assertEqual(ids,import_audio([self.a['path']],lambda _:None))
            database.save_analysis(ids[0],{'test':True})
            self.assertIsNotNone(database.tracks()[0]['analysis'])
            # Rename needs closed handles on Windows.
            database.DB.rename(folder/'renamed.db')


    def test_preparation_status_is_added_to_existing_catalogue(self):
        folder = self.folder / 'upgrade'
        folder.mkdir()
        db = folder / 'music.db'
        with closing(sqlite3.connect(db)) as con, con:
            con.executescript("""
                CREATE TABLE tracks (
                    id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
                    fingerprint TEXT NOT NULL, duration REAL NOT NULL, analysis TEXT
                );
                INSERT INTO tracks VALUES (1, 'song.wav', 'Song', 'fp', 10, '{"beats":[1]}');
            """)
        with patch.multiple(database, DATA=folder, CACHE=folder/'cache', OUTPUT=folder/'output', DB=db):
            track, = database.tracks()
            self.assertEqual(json.loads(track['analysis']), {'beats': [1]})
            self.assertIsNone(track['preparation_error'])
            database.save_preparation_error(track, 'test failure')
            self.assertEqual(database.tracks()[0]['preparation_error'], 'test failure')
            database.put_track(track['path'], 'Song', 'replacement', 10)
            database.save_preparation_error(track, 'stale failure')
            database.save_analysis(track['id'], {'fingerprint': 'fp', 'beats': [1]})
            fresh, = database.tracks()
            self.assertIsNone(fresh['analysis'])
            self.assertIsNone(fresh['preparation_error'])

    def test_legacy_database_is_backed_up_before_migration(self):
        folder = self.folder / 'legacy'
        db = folder / 'music.db'
        cache = folder / 'cache'
        cache.mkdir(parents=True)
        cached = cache / 'analysis.json'
        cached.write_text('{"beats": [1]}', encoding='utf-8')
        with patch.multiple(database, DATA=folder, CACHE=cache, OUTPUT=folder/'output', DB=db):
            database.initialise()
            track_id = database.put_track('song.wav', 'Song', 'fingerprint', 10)
            database.save_analysis(track_id, {'beats': [1]})
            expected = database.tracks()
            with closing(sqlite3.connect(db)) as legacy, legacy:
                legacy.execute('PRAGMA journal_mode=WAL')
                legacy.executescript("""
                    CREATE TABLE queue (position INTEGER PRIMARY KEY, track_id INTEGER NOT NULL);
                    INSERT INTO queue VALUES (0, 1), (1, 1);
                    CREATE TABLE ratings (score INTEGER);
                    INSERT INTO ratings VALUES (4);
                    CREATE TABLE pair_settings (settings TEXT);
                    INSERT INTO pair_settings VALUES ('legacy');
                """)
                with patch.object(database, 'NamedTemporaryFile', side_effect=OSError('backup unavailable')):
                    with self.assertRaisesRegex(OSError, 'backup unavailable'):
                        database.initialise()
                self.assertEqual(database.obsolete_tables(legacy), {'queue', 'ratings', 'pair_settings'})
                self.assertEqual(database.tracks(), expected)
                self.assertEqual(database.obsolete_tables(legacy), set())

            self.assertEqual(database.tracks(), expected)
            self.assertEqual(json.loads(cached.read_text(encoding='utf-8')), {'beats': [1]})
            backup, = folder.glob('music.db.pre-migration-*.bak')
            with closing(sqlite3.connect(backup)) as con:
                self.assertEqual(con.execute('PRAGMA integrity_check').fetchone(), ('ok',))
                self.assertEqual(con.execute('SELECT track_id FROM queue ORDER BY position').fetchall(), [(1,), (1,)])
                self.assertEqual(con.execute('SELECT score FROM ratings').fetchall(), [(4,)])
                self.assertEqual(con.execute('SELECT settings FROM pair_settings').fetchall(), [('legacy',)])
                self.assertEqual(con.execute('SELECT analysis FROM tracks').fetchone(), (expected[0]['analysis'],))


if __name__=='__main__':
    unittest.main()
