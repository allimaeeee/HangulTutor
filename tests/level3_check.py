import sys, os, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from hangultutor import analyze, Config, synth, ipa, hangul
from hangultutor.reference import ReferenceStore

def say(ipa_with_spaces, f0=150, scale=1.08, gap=0.0, noise=0.002, seed=1):
    parts=[np.zeros(6400)]
    for w in ipa_with_spaces.split(" "):
        x,_=synth.sequence(ipa.tokenize(w),f0,scale); parts += [x, np.zeros(int(gap*16000))]
    y=np.concatenate(parts+[np.zeros(6400)])
    return (y+noise*np.random.default_rng(seed).standard_normal(len(y))).astype("f4")

if __name__=="__main__":
    be=sys.argv[1] if len(sys.argv)>1 else "lpc"
    cfg=Config(formant_backend=be); store=ReferenceStore(tempfile.mkdtemp(),cfg)
    def run(label, audio, target):
        t=time.time(); w=analyze(audio,[target],cfg=cfg,store=store,include_visuals=False)['words'][0]
        bad=[t_['token'] for t_ in w.get('tokens',[]) if not t_['ok']]
        print(f"{label:46s} score={w.get('score')} pass={w.get('passed')} bad={bad} pauses={w.get('timing',{}).get('pauses')} {time.time()-t:.1f}s")
        return w
    S1="저는 한국어를 공부해요"; S2="국물이 맛있어요"
    print(S1,"->",hangul.to_ipa(S1)); print(S2,"->",hangul.to_ipa(S2))
    for f0,sc in ((100,.95),(150,1.08),(210,1.2)):
        run(f"S1 correct, no pauses, f0={f0}", say(hangul.to_ipa(S1),f0,sc), S1)
    run("S1 correct, 600 ms pauses", say(hangul.to_ipa(S1),150,1.08,gap=0.6), S1)
    run("S1 correct, 600 ms pauses, IPA target", say(hangul.to_ipa(S1),150,1.08,gap=0.6), hangul.to_ipa(S1))
    run("S1 mixed Hangul+IPA target", say(hangul.to_ipa(S1),150,1.08), "저는 "+hangul.to_ipa("한국어를")+" 공부해요")
    wrong=hangul.to_ipa(S1).replace("kʌ","ki",1)
    run("S1 one vowel wrong (ʌ->i)", say(wrong), S1)
    run("S2 correct (국물이 맛있어요)", say(hangul.to_ipa(S2)), S2)
    run("S2 ignores nasalisation (kuk̚mul)", say(hangul.to_ipa(S2).replace("kuŋmul","kuk̚mul")), S2)
    long="저는 한국어를 공부해요 그리고 국물이 맛있어요 오늘은 학교에 갔어요"
    run("long 3-phrase sentence, pauses", say(hangul.to_ipa(long),150,1.08,gap=0.4), long)
