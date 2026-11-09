"""Offline stereo rendering: independent stem envelopes and temporary tempo curves."""
from pathlib import Path
import json
import math
import shutil
import subprocess
import tempfile
import numpy as np
import soundfile as sf
from structure import smooth
from transition_planner import choose, validate

SR = 44100
STEMS = ('vocals', 'drums', 'bass', 'other')


def check_ffmpeg():
    if not shutil.which('ffmpeg'):
        raise RuntimeError('FFmpeg is not on PATH.')
    result = subprocess.run(['ffmpeg','-hide_banner','-filters'], capture_output=True, text=True)
    if 'rubberband' not in result.stdout:
        raise RuntimeError('This FFmpeg build lacks Rubber Band. Use the full Gyan build.')


def read_audio(path, start=0., end=None):
    with sf.SoundFile(path) as file:
        if file.samplerate != SR or file.channels != 2:
            raise ValueError(f'Expected 44.1 kHz stereo cache: {path}')
        first = max(0, round(start*SR))
        last = len(file) if end is None else min(len(file), round(end*SR))
        if first >= last:
            return np.zeros((0,2), np.float32)
        file.seek(first)
        x = file.read(last-first, dtype='float32', always_2d=True)
    if not np.isfinite(x).all():
        raise ValueError('Audio contains non-finite samples.')
    return x


def fit(x, length):
    return np.pad(x[:length], ((0,max(0,length-len(x))),(0,0)))


def source_at_output(t, rate, hold, recovery):
    """Integral of speed. The derivative reaches 1 smoothly after recovery."""
    t = np.asarray(t, dtype=float)
    if recovery <= 0:
        return rate*np.minimum(t,hold)+np.maximum(0,t-hold)
    r = np.clip(t-hold,0,recovery)
    u = r/recovery
    return (rate*np.minimum(t,hold) + rate*r
            + (1-rate)*recovery*(u**3-.5*u**4)
            + np.maximum(0,t-hold-recovery))


def output_at_source(source, rate, hold, recovery):
    times = np.linspace(0, hold+recovery+10, 4000)
    return float(np.interp(source, source_at_output(times,rate,hold,recovery), times))


def tempo_prefix(x, rate, hold, recovery):
    """Process only an opening; append untouched original samples after recovery.

    FFmpeg commands are on input timestamps, derived from the output speed curve.
    Filter buffering can cause small beat errors; do not claim sample-exact warping.
    """
    if abs(rate-1) < .001:
        return x.copy(), 0.
    check_ffmpeg()
    end_output = hold+recovery
    source_end = float(source_at_output(end_output,rate,hold,recovery))
    join = round(.05*SR)
    source_sample = round(source_end*SR)
    if len(x) < source_sample+SR//2:
        raise ValueError('Incoming audio is too short for tempo recovery.')
    commands = []
    for delta in np.linspace(0,recovery,max(2,round(recovery/.025)+1)):
        speed = rate+(1-rate)*float(smooth(delta/recovery))
        timestamp = float(source_at_output(hold+delta,rate,hold,recovery))
        commands.append(f'{timestamp:.8f} rubberband@tempo tempo {speed:.9f}')
    graph = ("asendcmd=c='"+';'.join(commands)+"',"
             f'rubberband@tempo=tempo={rate:.9f}:pitch=1:channels=together')
    with tempfile.TemporaryDirectory() as directory:
        source, target = Path(directory)/'in.wav', Path(directory)/'out.wav'
        sf.write(source, x[:source_sample+SR//2], SR, subtype='FLOAT')
        result = subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),'-af',graph,
            '-c:a','pcm_f32le',str(target)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError('Tempo rendering failed: '+result.stderr[-1500:])
        warped, sr = sf.read(target,dtype='float32',always_2d=True)
    required = round(end_output*SR)
    if sr != SR or len(warped) < required or not np.isfinite(warped).all():
        raise RuntimeError('Tempo filter returned incomplete audio.')
    # Match processed and original source positions. Original tail is bit-identical
    # in float working precision beyond this short equal-gain join.
    out = warped[:required].copy()
    tail = x[source_sample-join:]
    f = smooth(np.linspace(0,1,join)).astype(np.float32)[:,None]
    out[-join:] = out[-join:]*(1-f)+tail[:join]*f
    return np.concatenate([out,tail[join:]]), end_output


def looped_input(b, plan, source_end):
    arrays = []
    for name in (*STEMS,'original'):
        path = b['decoded'] if name == 'original' else b['stems'][name]
        x = read_audio(path,plan['b_start'],source_end)
        if plan['loop_seconds'] > 0:
            loop = read_audio(path,plan['loop_start'],plan['loop_end'])
            wanted = round(plan['loop_seconds']*SR)
            if len(loop) < SR//10:
                raise ValueError('Instrumental loop is too short.')
            repeats = math.ceil(wanted/len(loop))
            intro = np.tile(loop,(repeats,1))[:wanted].copy()
            # 8 ms seam repair retains exact loop/bar length.
            seam = min(round(.008*SR),len(loop)//4)
            f = smooth(np.linspace(0,1,seam)).astype(np.float32)[:,None]
            for boundary in range(len(loop),len(intro)+1,len(loop)):
                if boundary <= len(intro):
                    next_part = x[:seam] if boundary == len(intro) else intro[boundary:boundary+seam]
                    if len(next_part) == seam:
                        intro[boundary-seam:boundary] = intro[boundary-seam:boundary]*(1-f)+next_part*f
            x = np.concatenate([intro,x])
        arrays.append(x)
    lengths = [len(x) for x in arrays]
    if max(lengths)-min(lengths) > 2:
        raise ValueError('Incoming stems have unequal lengths.')
    # Keep the reconstruction residual with the melodic stem. When all gains
    # recover, this sums back to the original decoded mixture.
    original = arrays.pop()
    count = min(min(lengths),len(original))
    arrays = [x[:count] for x in arrays]
    arrays[3] += original[:count]-sum(arrays)
    # Warp every stem in one eight-channel operation, preserving common timing.
    return np.concatenate([x[:min(lengths)] for x in arrays],axis=1)


def envelopes(plan, length, vocal_handover=None):
    t = np.arange(length)/SR
    pre, post = plan['overlap'], plan['a_end']-plan['a_switch']
    end = pre+post
    p = np.clip(t/end,0,1)
    a, b = {}, {}
    if plan['strategy'] == 'crossfade':
        for stem in STEMS:
            a[stem] = np.cos(smooth(p)*np.pi/2)
            b[stem] = np.sin(smooth(p)*np.pi/2)
        return a,b
    if plan['strategy'] == 'beat_blend':
        drum = smooth((t-(pre*.35))/max(.1,pre*.65+post))
    else:
        # Deliberately avoid two unmatched drum grids; instrument overlap remains.
        drum = smooth((t-(pre-.025))/.05)
    a['drums'], b['drums'] = np.sqrt(1-drum), np.sqrt(drum)
    bass = smooth((t-(pre-.12))/.24)
    a['bass'], b['bass'] = 1-bass, bass
    clash = plan.get('harmony') is not None and plan['harmony'] < .65
    if clash:
        melodic_a = smooth(t/max(.1,pre*.60))
        melodic_b = smooth((t-pre*.45)/max(.1,pre*.55))
    else:
        melodic_a = melodic_b = smooth(p)
    a['other'] = np.cos(melodic_a*np.pi/2)
    b['other'] = np.sin(melodic_b*np.pi/2)
    hand = pre if vocal_handover is None else vocal_handover
    # A yields immediately before B's first retained vocal activity.
    a['vocals'] = 1-smooth((t-(hand-.16))/.16)
    b['vocals'] = smooth((t-max(0.,hand-.025))/.025)
    return a,b


def transition_audio(a,b,plan):
    validate(plan,a,b)
    pre = plan['overlap']
    post = plan['a_end']-plan['a_switch']
    hold = pre+post
    requested = hold+max(plan['recovery'],8.)+2.
    source_needed = float(source_at_output(requested,plan['rate'],hold,plan['recovery']))
    loop = plan['loop_seconds']
    source_end = min(b['duration'],plan['b_start']+max(0.,source_needed-loop)+.6)
    combined = looped_input(b,plan,source_end)
    combined, recovered = tempo_prefix(combined,plan['rate'],hold,plan['recovery'])
    length = min(len(combined), round(requested*SR))
    if length < round(hold*SR):
        raise ValueError('Incoming track ends during the overlap.')
    combined = combined[:length]
    incoming = {s:combined[:,i*2:(i+1)*2] for i,s in enumerate(STEMS)}
    outgoing = {s:fit(read_audio(a['stems'][s],plan['a_start'],plan['a_end']),length) for s in STEMS}
    original_a = fit(read_audio(a['decoded'],plan['a_start'],plan['a_end']),length)
    outgoing['other'] += original_a-sum(outgoing.values())
    # First audible B phrase. Looped material was checked as vocal-free.
    entries = [max(x,plan['b_start']) for x,y in b['vocal_regions'] if y > plan['b_start']]
    vocal_handover = None
    if entries:
        position = entries[0]-plan['b_start']+loop
        vocal_handover = output_at_source(position,plan['rate'],hold,plan['recovery'])
        vocal_handover = min(vocal_handover,hold)
    env_a,env_b = envelopes(plan,length,vocal_handover)
    # Attenuation only; recover B to its source level after the transition.
    a_ref = sum(outgoing.values())[max(0,round((pre-4)*SR)):max(1,round(pre*SR))]
    b_ref = sum(incoming.values())[round(pre*SR):min(length,round((pre+4)*SR))]
    rms_a = float(np.sqrt(np.mean(a_ref.astype(float)**2)))
    rms_b = float(np.sqrt(np.mean(b_ref.astype(float)**2)))
    difference = 20*math.log10(max(rms_a,1e-6)/max(rms_b,1e-6))
    gain_a_db = min(0., max(-6., -difference))
    gain_b_db = min(0., max(-6., difference))
    t = np.arange(length)/SR
    gain_a = 10**((gain_a_db*smooth(t/max(pre*.5,.1)))/20)
    gain_seconds = max(.05,min(8.,length/SR-hold-.05))
    recovery_gain = 1-smooth((t-hold)/gain_seconds)
    gain_b = 10**(gain_b_db*recovery_gain/20)
    mixed = np.zeros((length,2),np.float32)
    for name in STEMS:
        mixed += outgoing[name]*(env_a[name]*gain_a)[:,None]
        mixed += incoming[name]*(env_b[name]*gain_b)[:,None]
    # Track exact sample cursors, including independent rounding at the
    # recovery join. A one-sample error would create a phase jump at the tail.
    if abs(plan['rate']-1) < .001:
        consumed_samples = length-round(loop*SR)
    else:
        end_output = hold+plan['recovery']
        source_join = round(float(source_at_output(end_output,plan['rate'],hold,plan['recovery']))*SR)
        consumed_samples = source_join+length-round(end_output*SR)-round(loop*SR)
    actual = dict(plan, rendered_seconds=length/SR,
        b_consumed_seconds=(round(plan['b_start']*SR)+consumed_samples)/SR,
        normal_speed_seconds=recovered,
        vocal_handover_seconds=vocal_handover,
        gain_a_db=gain_a_db,gain_b_db=gain_b_db,
        engine_notes=['Tempo commands are frame-timed; beat alignment is not sample-exact.',
                      'Vocal activity and section boundaries are estimates requiring listening.'])
    if not np.isfinite(mixed).all():
        raise ValueError('Non-finite mixed samples.')
    return mixed,actual


def write_segment(writer,path,start,end,gain=.65):
    with sf.SoundFile(path) as file:
        file.seek(min(len(file),max(0,round(start*SR))))
        remaining = max(0,min(len(file),round(end*SR))-file.tell())
        while remaining:
            block = file.read(min(remaining,SR*8),dtype='float32',always_2d=True)
            writer.write(block*gain)
            remaining -= len(block)


def finalise(raw,target):
    # Measure one shared attenuation, then stream the final WAV: no hard clipping.
    peak = 0.
    with sf.SoundFile(raw) as file:
        for block in file.blocks(blocksize=SR*8,dtype='float32',always_2d=True):
            peak = max(peak,float(np.max(np.abs(block))))
    gain = min(1.,.97/max(peak,1e-12))
    with sf.SoundFile(raw) as file, sf.SoundFile(target,'w',SR,2,subtype='PCM_24') as out:
        for block in file.blocks(blocksize=SR*8,dtype='float32',always_2d=True):
            out.write(block*gain)
    return {'sample_peak_before_attenuation':peak,'output_gain_db':20*math.log10(gain)}


def render_pair(a,b,plan,folder,report=print):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    report('Rendering stem transition and tempo recovery')
    mixed,actual = transition_audio(a,b,plan)
    lead = min(8.,plan['a_start'])
    start = plan['a_start']-lead
    raw = folder/'preview-working.wav'
    with sf.SoundFile(raw,'w',SR,2,subtype='FLOAT') as out:
        write_segment(out,a['decoded'],start,plan['a_start'])
        out.write(mixed*.65)
        # Enough original tail to hear recovery and the arrival.
        tail_end = min(b['duration'],actual['b_consumed_seconds']+8)
        write_segment(out,b['decoded'],actual['b_consumed_seconds'],tail_end)
    adaptive = folder/'adaptive.wav'
    actual.update(finalise(raw,adaptive))
    raw.unlink()
    actual['working_headroom_db'] = 20*math.log10(.65)
    actual['preview_overlap_seconds'] = lead
    actual['preview_switch_seconds'] = lead+plan['overlap']
    actual['preview_a_source_start'] = start
    # Conventional five-second crossfade at the SAME switch cue for comparison.
    baseline = folder/'fixed-crossfade.wav'
    fade = min(5.,plan['a_switch']-start,b['duration']-plan['b_start'])
    aa = read_audio(a['decoded'],start,plan['a_switch'])
    bb = read_audio(b['decoded'],plan['b_start'],min(b['duration'],plan['b_start']+len(mixed)/SR+8))
    n = min(round(fade*SR),len(aa),len(bb))
    p = np.linspace(0,1,n,dtype=np.float32)[:,None]
    baseline_audio = np.concatenate([aa[:-n], aa[-n:]*(1-p)+bb[:n]*p,bb[n:]])*.65
    raw = folder/'baseline-working.wav'
    sf.write(raw,baseline_audio,SR,subtype='FLOAT')
    finalise(raw,baseline)
    raw.unlink()
    (folder/'plan.json').write_text(json.dumps(actual,indent=2,allow_nan=False),encoding='utf-8')
    report(f'Preview ready: {adaptive.name}')
    return str(adaptive),str(baseline),actual


def render_queue(analyses,target,report=print,bars=2,style='auto',pair_options=None):
    """Stream a prepared queue. Every song returns to original audio before its exit."""
    if len(analyses) < 2:
        raise ValueError('Add at least two songs to the queue.')
    target = Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    raw = target.with_suffix('.working.wav')
    plans = []
    cursor = 0.
    try:
        with sf.SoundFile(raw,'w',SR,2,subtype='FLOAT') as out:
            for i,(a,b) in enumerate(zip(analyses,analyses[1:])):
                report(f'Preparing transition {i+1}/{len(analyses)-1}: {a["title"]} → {b["title"]}')
                options = dict(bars=bars,style=style)
                options.update((pair_options or {}).get(i,{}))
                plan = choose(a,b,min_a=cursor+1.,**options)
                mixed,actual = transition_audio(a,b,plan)
                write_segment(out,a['decoded'],cursor,plan['a_start'])
                actual['queue_overlap_seconds'] = out.tell()/SR
                actual['queue_switch_seconds'] = out.tell()/SR+plan['overlap']
                out.write(mixed*.65)
                cursor = actual['b_consumed_seconds']
                plans.append(actual)
            write_segment(out,analyses[-1]['decoded'],cursor,analyses[-1]['duration'])
        metrics = finalise(raw,target)
    finally:
        raw.unlink(missing_ok=True)
    target.with_suffix('.json').write_text(json.dumps({'transitions':plans,**metrics},indent=2,allow_nan=False))
    return str(target)
