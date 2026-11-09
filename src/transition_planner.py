"""Transparent candidate search. Chooses cues for the given pair, never another song."""
import math
import numpy as np
from structure import harmony, local_tempo, vocal_cost


def nearest_descriptor(analysis, time):
    values = analysis.get('descriptors', [])
    return min(values, key=lambda d: abs(d['time']-time)) if values else {'chroma':[0.]*12, 'rms':0.}


def boundary_strength(analysis, time):
    return max((v['strength']*max(0., 1-abs(v['time']-time)/2)
                for v in analysis['boundaries']), default=0.)


def validate(plan, a, b):
    numbers = ['a_start','a_switch','a_end','b_start','b_cue','overlap','rate','recovery','loop_seconds']
    if not all(math.isfinite(plan[key]) for key in numbers):
        raise ValueError('Plan contains a non-finite number.')
    if not (0 <= plan['a_start'] < plan['a_switch'] <= plan['a_end'] <= a['duration']):
        raise ValueError('Outgoing transition is outside the track.')
    if not (0 <= plan['b_start'] < b['duration'] and plan['b_start'] <= plan['b_cue'] < b['duration']):
        raise ValueError('Incoming cue is outside the track.')
    if not .88 <= plan['rate'] <= 1.12:
        raise ValueError('Tempo adjustment exceeds the 12% safety limit.')
    if plan['overlap'] <= 0 or plan['recovery'] < 0 or plan['loop_seconds'] < 0:
        raise ValueError('Invalid overlap/recovery length.')
    return plan


def choose(a, b, near_a=None, near_b=None, bars=2, style='auto', min_a=0.):
    if bars not in (1, 2, 4):
        raise ValueError('Choose 1, 2 or 4 bars.')
    if style not in ('auto', 'blend', 'handover'):
        raise ValueError('Unknown transition style.')
    for value, data in ((near_a, a), (near_b, b)):
        if value is not None and (not math.isfinite(value) or not 0 <= value < data['duration']):
            raise ValueError('Requested cue is outside the track.')
    da, db = np.asarray(a['downbeats']), np.asarray(b['downbeats'])
    # A cue must precede the active ending, not live in a trailing silent tail.
    end_a = min(a['duration'], a['active_end'])
    if len(da) < 3 or len(db) < 3:
        return fallback(a, b, near_a, near_b, min_a)
    target_a = near_a if near_a is not None else end_a*.80
    window = 4 if near_a is not None else max(12., end_a*.18)
    candidates_a = da[(abs(da-target_a) <= window) & (da > min_a+4) & (da < end_a-.2)]
    if not len(candidates_a):
        return fallback(a, b, near_a, near_b, min_a)
    first_voice = next((r[0] for r in b['vocal_regions'] if r[0] >= db[0]), None)
    target_b = near_b if near_b is not None else (first_voice if first_voice is not None else db[min(4,len(db)-1)])
    candidates_b = db[(abs(db-target_b) <= (5 if near_b is not None else 8)) & (db < b['duration']-3)]
    if not len(candidates_b):
        candidates_b = db[:min(8, len(db))]
    candidates = []
    for cue_a in candidates_a:
        bpm_a, reliable_a = local_tempo(a['beats'], cue_a)
        for cue_b in candidates_b:
            bpm_b, reliable_b = local_tempo(b['beats'], cue_b)
            ratio = bpm_a/bpm_b if bpm_a and bpm_b else 1.
            matching = reliable_a >= .85 and reliable_b >= .85 and .88 <= ratio <= 1.12
            if style == 'blend' and not matching:
                continue
            mode = 'beat_blend' if matching and style != 'handover' else 'stem_handover'
            rate = float(ratio) if mode == 'beat_blend' else 1.
            index_b = int(np.argmin(abs(db-cue_b)))
            requested_bars = bars if mode == 'beat_blend' else min(bars, 2)
            index_start = max(0, index_b-requested_bars)
            b_start = float(db[index_start])
            # A clean one-bar instrumental loop creates mix space for short intros.
            loop_start = loop_end = loop_seconds = 0.
            missing_bars = requested_bars - (index_b-index_start)
            if missing_bars > 0 and len(db) > 1:
                for left, right in zip(db[:index_b+1], db[1:index_b+2]):
                    if right > cue_b+.01:
                        continue
                    if not any(x < right and y > left for x,y in b['vocal_regions']):
                        loop_start, loop_end = float(left), float(right)
                        loop_seconds = float((right-left)*missing_bars)
                        break
            pre = (float(cue_b)-b_start+loop_seconds)/rate
            if pre < .5:
                continue
            post = min(.5 if mode == 'stem_handover' else 1., end_a-float(cue_a))
            a_start = float(cue_a)-pre
            if a_start < min_a or a_start < 0 or post <= .05:
                continue
            desc_a, desc_b = nearest_descriptor(a, cue_a), nearest_descriptor(b, cue_b)
            compatible = harmony(desc_a['chroma'], desc_b['chroma'])
            energy_db = 20*math.log10(max(desc_b['rms'],1e-6)/max(desc_a['rms'],1e-6))
            # Prefer structure evidence + a gap in A; these are explicit heuristics.
            vocal_penalty = vocal_cost(a['vocal_regions'], float(cue_a))
            novelty_a, novelty_b = boundary_strength(a, cue_a), boundary_strength(b, cue_b)
            score = (2*vocal_penalty - 2*novelty_a - novelty_b
                     + (2 if near_a is not None else 1)*abs(float(cue_a)-target_a)/max(window,1)
                     + abs(float(cue_b)-target_b)/8
                     + min(abs(energy_db),18)/18
                     + (.4 if mode == 'stem_handover' else 0))
            reasons = [f'{requested_bars}-bar instrument introduction; drums and bass have separate handovers.',
                       'Cue ranking uses measured structure changes, vocal activity gaps and energy.']
            if mode == 'beat_blend':
                reasons.append(f'Local tempo matched at {rate:.3f}×, then smoothly restored to 1×.')
            else:
                reasons.append('Tempos differ or grid is uncertain: keep original speed and exchange drums at the switch.')
            if loop_seconds:
                reasons.append('Repeat a vocal-free intro bar to create enough overlap.')
            if compatible is not None and compatible < .65:
                reasons.append('Low chroma compatibility: reduce simultaneous melodic material.')
            warnings = []
            if vocal_penalty:
                warnings.append('A has vocal activity near the cue; inspect the vocal handover by ear.')
            if max(novelty_a,novelty_b) < .3:
                warnings.append('Weak section-boundary evidence; consider adjusting the cue.')
            candidates.append(dict(strategy=mode, a_start=a_start, a_switch=float(cue_a),
                a_end=float(cue_a)+post, b_start=b_start, b_cue=float(cue_b),
                overlap=pre, rate=rate, recovery=8. if abs(rate-1) > .001 else 0.,
                loop_seconds=loop_seconds, loop_start=loop_start, loop_end=loop_end,
                harmony=compatible, energy_difference_db=energy_db,
                bpm_a=bpm_a, bpm_b=bpm_b, grid_reliability=min(reliable_a,reliable_b),
                score=float(score), reasons=reasons, warnings=warnings))
    if not candidates:
        if style == 'blend':
            raise ValueError('No reliable beat blend fits these cues within ±12% tempo. Try Auto or different cues.')
        return fallback(a, b, near_a, near_b, min_a)
    plan = min(candidates, key=lambda item: item['score'])
    plan['alternatives'] = [{k:c[k] for k in ('a_switch','b_cue','strategy','score')}
                            for c in sorted(candidates, key=lambda item:item['score'])[1:6]]
    plan['a_title'], plan['b_title'] = a['title'], b['title']
    return validate(plan, a, b)


def fallback(a, b, near_a, near_b, min_a=0.):
    end = min(a['duration'], a['active_end'])
    switch = min(end-.05, near_a if near_a is not None else end-.5)
    start_b = near_b if near_b is not None else 0.
    overlap = min(2., switch-min_a, (b['duration']-start_b)/2)
    if overlap < .1:
        raise ValueError('Not enough audio remains for a transition.')
    plan = dict(strategy='crossfade', a_start=switch-overlap, a_switch=switch,
                a_end=min(end,switch+.05), b_start=start_b, b_cue=start_b+overlap,
                overlap=overlap, rate=1., recovery=0., loop_seconds=0., loop_start=0., loop_end=0.,
                harmony=None, energy_difference_db=0., grid_reliability=0., score=None,
                a_title=a['title'], b_title=b['title'], alternatives=[],
                reasons=['Insufficient grid/cue evidence: short overlapping crossfade.'],
                warnings=['No reliable beat/section alignment for this pair.'])
    return validate(plan, a, b)
