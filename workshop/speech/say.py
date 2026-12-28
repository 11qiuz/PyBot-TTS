"""One utterance or a long-lived local JSON Lines speaker for a dialogue system."""
from pathlib import Path
import base64,json,argparse,sys
if __package__:
    from .client import export,voices,loads
    from .session import Engine
    from .catalog import D
else:
    from client import export,voices,loads
    from session import Engine
    from catalog import D

def parse(doc):
    if not isinstance(doc,dict)or not set(doc)<=set(('id','voice','score'))or not isinstance(doc.get('score'),dict):
        raise ValueError('需要包含 voice 和 score 的 JSON 对象。')
    if not isinstance(doc.get('voice'),str):raise ValueError('voice 应为本机声线编号。')
    if 'id'in doc and type(doc['id'])not in(int,str):raise ValueError('请求编号只能用整数或文字。')
    return doc['voice'],doc['score']

def request(engine,doc,opts):
    voice,spec=parse(doc)
    if opts.describe:
        tasks=engine.describe(voice,spec)
        return dict(ok=True,voice=voice,spoken=''.join(t['spoken']for t in tasks),parts=tasks)
    audio,data=engine.render(voice,spec)
    result={k:data[k]for k in ('voice','label','spoken','rate','samples','seconds','wall','rtf','sha256','events')}
    if opts.inline:result['wav_base64']=base64.b64encode(audio).decode('ascii')
    else:
        folder=export((audio,data),opts.out)
        result.update(wav=str(folder/'voice.wav'),trace=str(folder/'trace.json'),score=str(folder/'score.json'))
    return dict(ok=True,**result)

def send(value):print(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False),flush=True)

def main():
    cli=argparse.ArgumentParser(description='本机表演。发声器接受 JSON，返回带时标的 JSON。')
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('document',nargs='?',type=Path,help='含 voice、score 的 UTF-8 JSON 文件，- 则读标准输入')
    group.add_argument('--stream',action='store_true',help='常驻。标准输入输出每行一个 JSON 对象')
    group.add_argument('--voices',action='store_true',help='列出已安装的声线')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--out',type=Path,help='指定新试听目录的上级文件夹')
    mode.add_argument('--inline',action='store_true',help='不写文件，直接返回 WAV base64')
    mode.add_argument('--describe',action='store_true',help='返回分段、实际朗读用字和指令，不出声')
    opts=cli.parse_args()
    if opts.voices:
        send(dict(ok=True,voices=voices()));return 0
    if opts.out is not None:
        opts.out=opts.out.expanduser().resolve()
    def decode_line(raw):return loads(raw.decode('utf-8-sig'))
    try:
        with Engine()as engine:
            if not opts.stream:
                raw=sys.stdin.buffer.read()if str(opts.document)=='-' else opts.document.read_bytes()
                doc=decode_line(raw)
                reply=request(engine,doc,opts)
                if 'id' in doc:reply['id']=doc['id']
                send(reply);return 0
            for raw in sys.stdin.buffer:
                if not raw.strip():continue
                ticket=None
                try:
                    doc=decode_line(raw)
                    if isinstance(doc,dict)and type(doc.get('id'))in(int,str):ticket=doc['id']
                    result=request(engine,doc,opts)
                except (ValueError,TypeError,KeyError,OSError)as exc:
                    result=dict(ok=False,error=str(exc)or type(exc).__name__)
                if ticket is not None:result['id']=ticket
                send(result)
        return 0
    except Exception as exc:
        send(dict(ok=False,error=str(exc)or type(exc).__name__));return 1

if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
