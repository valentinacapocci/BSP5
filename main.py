"""One entry point: GUI by default; CLI commands support repeatable evaluation."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))


def main():
    parser = argparse.ArgumentParser(description='BSP5 Adaptive Music Transition System')
    commands = parser.add_subparsers(dest='command')
    commands.add_parser('doctor',help='Check installed components without downloading models')
    imp = commands.add_parser('import',help='Import local audio by reference')
    imp.add_argument('paths',nargs='+')
    pair = commands.add_parser('pair',help='Analyse and render two imported song IDs')
    pair.add_argument('a',type=int)
    pair.add_argument('b',type=int)
    pair.add_argument('--a-cue',type=float)
    pair.add_argument('--b-cue',type=float)
    pair.add_argument('--bars',type=int,choices=[1,2,4],default=2)
    pair.add_argument('--style',choices=['auto','blend','handover'],default='auto')
    commands.add_parser('list',help='Show imported songs')
    args = parser.parse_args()
    if args.command == 'doctor':
        import importlib
        import importlib.metadata
        from audio_engine import check_ffmpeg
        check_ffmpeg()
        for module,distribution in [('numpy','numpy'),('scipy','scipy'),('librosa','librosa'),
                ('soundfile','soundfile'),('PySide6','PySide6'),('torch','torch'),
                ('torchaudio','torchaudio'),('beat_this.inference','beat-this'),('demucs','demucs')]:
            importlib.import_module(module)
            print(f'OK {distribution}: {importlib.metadata.version(distribution)}')
        print('FFmpeg + Rubber Band available. Models download on first analysis, not during this check.')
    elif args.command == 'import':
        from importer import import_audio
        print('Imported IDs:',import_audio(args.paths))
    elif args.command == 'list':
        from database import tracks
        for track in tracks():
            print(f'{track["id"]}: {track["title"]} ({track["duration"]:.1f}s)')
    elif args.command == 'pair':
        from database import OUTPUT, tracks
        from analyzer import prepare
        from transition_planner import choose
        from audio_engine import render_pair
        lookup = {t['id']:t for t in tracks()}
        if args.a not in lookup or args.b not in lookup:
            parser.error('Unknown ID. Import audio first, then run list.')
        a,b = prepare(lookup[args.a]),prepare(lookup[args.b])
        plan = choose(a,b,args.a_cue,args.b_cue,args.bars,args.style)
        adaptive,baseline,actual = render_pair(a,b,plan,OUTPUT/f'pair-{args.a}-{args.b}')
        print(json.dumps(actual,indent=2))
        print('Adaptive:',adaptive,'\nFixed crossfade:',baseline)
    else:
        from gui import launch
        return launch()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError,ValueError,FileNotFoundError) as error:
        print(f'Error: {error}',file=sys.stderr)
        raise SystemExit(1)
