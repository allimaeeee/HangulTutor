"""Build the speech-driven behavior graph (.brd) for the Hangul recorder.

    python3 ctat/build_speech_brd.py [out.brd]

Replaces the typed-romanisation steps of concept_test.brd with the components ctat/hangul_recorder.js reports to:
  word<i>  UpdateTextField  "pass"                       -> correct edge (carries the item's skills)
  word<i>_skip  UpdateTextField  "skip"                  -> correct edge on its OWN selection, carrying no skills
  word<i>  UpdateTextField  "fail:<category>"            -> one buggy edge per category (compare.CATEGORIES)
  done     ButtonPressed    -1                           -> last step
The graph is `unordered`, so the batch always completes: a failed item never blocks the others. XML shapes (header, node,
correct/buggy edge, rule tags) are copied from the original concept_test.brd.
"""
import sys
import uuid
from xml.sax.saxutils import escape

CATEGORIES = ["aspiration", "pitch", "vowel", "voicing", "other"]       # == hangultutor.compare.CATEGORIES
ITEMS = [("가", "ㄱ", "ㅏ"), ("갸", "ㄱ", "ㅑ"), ("리", "ㄹ", "ㅣ"), ("여", "ㅇ", "ㅕ"), ("시", "ㅅ", "ㅣ")]
BUGGY_MSG = {
    "aspiration": "Check the puff of air after the first sound. Hold your hand in front of your mouth and compare it with the example.",
    "pitch": "Listen to the pitch at the start of the vowel. It should start higher after a breathy sound and lower after a plain one.",
    "vowel": "The vowel was not quite right. Watch your jaw and lips, and compare with the example.",
    "voicing": "This sound should be voiced. Let your voice hum through the whole sound.",
    "other": "Listen to the example again and compare it with your recording.",
}
HEADER = ('<?xml version="1.0" standalone="yes"?>\n<stateGraph firstCheckAllStates="true" caseInsensitive="true" unordered="true" '
          'lockWidget="true" hintPolicy="Use Both Kinds of Bias" version="4.0" suppressStudentFeedback="Show All Feedback" '
          'highlightRightSelection="true" confirmDone="false" startStateNodeName="%(startStateNodeName)%" '
          'tutorType="Example-tracing Tutor">\n<startNodeMessages>\n'
          '<message> <verb>NotePropertySet</verb> <properties> <MessageType>StartProblem</MessageType> '
          '<ProblemName>empty</ProblemName> </properties> </message>\n'
          '<message> <verb>NotePropertySet</verb> <properties> <MessageType>StartStateEnd</MessageType> </properties> </message>\n'
          '</startNodeMessages>\n')


def cd(s):
    return f"<![CDATA[{s}]]>"


def node(uid, x, y, text=None):
    return (f'<node locked="false" doneState="false">\n<text>{text or "state%d" % uid}</text>\n<uniqueID>{uid}</uniqueID>\n'
            f'<dimension>\n<x>{x}</x>\n<y>{y}</y>\n</dimension>\n</node>\n')


def edge(uid, src, dst, selection, action, value, kind, hint, rules=(), buggy_msg=""):
    correct = kind == "Correct Action"
    msg = (f'<message><verb>NotePropertySet</verb><properties><MessageType>InterfaceAction</MessageType>'
           f'<transaction_id>{uuid.uuid4()}</transaction_id><Selection><value>{selection}</value></Selection>'
           f'<Action><value>{action}</value></Action><Input><value>{cd(value)}</value></Input></properties></message>')
    m = lambda tag, v: (f'<{tag}>\n<matcher>\n<matcherType>ExactMatcher</matcherType>\n'
                        f'<matcherParameter name="single">{cd(v)}</matcherParameter>\n</matcher>\n</{tag}>\n')
    rule_xml = "".join(f"<rule>\n<text>{cd(r)}</text>\n<indicator>-1</indicator>\n</rule>\n" for r in rules) or \
        "<rule>\n<text>unnamed</text>\n<indicator>-1</indicator>\n</rule>\n"
    return (f'<edge>\n<actionLabel preferPathMark="{"true" if correct else "false"}" minTraversals="1" maxTraversals="1">\n'
            f'<studentHintRequest></studentHintRequest>\n<stepSuccessfulCompletion></stepSuccessfulCompletion>\n'
            f'<stepStudentError></stepStudentError>\n<uniqueID>{uid}</uniqueID>\n{msg}\n'
            f'<buggyMessage>{escape(buggy_msg)}</buggyMessage>\n<successMessage></successMessage>\n<hintMessage>{cd(hint)}</hintMessage>\n'
            f'<callbackFn></callbackFn>\n<actionType>{kind}</actionType>\n<oldActionType>Correct Action</oldActionType>\n'
            f'<checkedStatus>Never Checked</checkedStatus>\n<matchers Concatenation="true">\n'
            f'{m("Selection", selection)}{m("Action", action)}{m("Input", value)}<Actor linkTriggered="false">Student</Actor>\n'
            f'</matchers>\n</actionLabel>\n<preCheckedStatus>No-Applicable</preCheckedStatus>\n{rule_xml}'
            f'<sourceID>{src}</sourceID>\n<destID>{dst}</destID>\n<traversalCount>0</traversalCount>\n</edge>\n')


def production_rule(name, pset):
    return (f"<productionRule>\n<ruleName>{cd(name)}</ruleName>\n<productionSet>{cd(pset)}</productionSet>\n"
            f"<label>{cd(name)}</label>\n<description>{cd(name + ' ' + pset)}</description>\n</productionRule>\n")


def build():
    n_items = len(ITEMS)
    nodes, edges, uid_e = [], [], 0
    state = lambda i: 1 + i                                  # state 1 = start; item i (0-based) goes state(i) -> state(i+1)
    next_node = n_items + 3                                  # 1..n_items+2 are the chain (incl. the 'done' step); leaves follow
    for i in range(n_items + 2):
        nodes.append(node(i + 1, 360, 2 + 100 * i, "empty" if i == 0 else None))
    for i, (syl, cons, vow) in enumerate(ITEMS):
        sel = f"word{i + 1}"
        uid_e += 1
        edges.append(edge(uid_e, state(i), state(i + 1), sel, "UpdateTextField", "pass", "Correct Action",
                          f"Record yourself saying {syl}.", rules=(f"{cons} consonant", f"{vow} vowels")))
        for k, cat in enumerate(CATEGORIES):
            uid_e += 1
            nodes.append(node(next_node, 560 + 150 * k, 2 + 100 * i))
            edges.append(edge(uid_e, state(i), next_node, sel, "UpdateTextField", f"fail:{cat}", "Buggy Action",
                              f"Record yourself saying {syl} again.", buggy_msg=BUGGY_MSG[cat]))
            next_node += 1
        # "Skip this one" advances like a pass but must earn no KC credit. CTAT attributes skill credit per STEP,
        # not per traversed link: a skip edge sharing the `word<i>` selection is credited with that step's skills even
        # when the edge itself carries none (measured: a lone word2=skip lifted ㄱ and ㅑ from 30% to 66%). So the skip
        # gets a selection of its own, with no skills anywhere on it - like the `done` step, which credits nothing.
        uid_e += 1
        edges.append(edge(uid_e, state(i), state(i + 1), sel + "_skip", "UpdateTextField", "skip", "Correct Action",
                          f"Press Skip only if you cannot record {syl} at all."))
    uid_e += 1
    edges.append(edge(uid_e, state(n_items), state(n_items) + 1, "done", "ButtonPressed", "-1", "Correct Action",
                      "Press Done when you have recorded every syllable."))
    skills = [("ㄱ", "consonant"), ("ㄹ", "consonant"), ("ㅇ", "consonant"), ("ㅅ", "consonant"),
              ("ㅏ", "vowels"), ("ㅑ", "vowels"), ("ㅣ", "vowels"), ("ㅕ", "vowels")]
    return HEADER + "".join(nodes) + "".join(edges) + "".join(production_rule(f"{n}", s) for n, s in skills) + "</stateGraph>\n"


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "ctat/speech_level1_batch.brd"
    doc = build()
    from xml.dom import minidom
    minidom.parseString(doc.encode("utf-8"))                 # well-formed or die
    open(out, "w", encoding="utf-8").write(doc)
    print(f"wrote {out}: {doc.count('<edge>')} edges, {doc.count('<node ')} nodes")
