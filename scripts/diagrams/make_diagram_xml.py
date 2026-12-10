import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "diagrams"
FONT = "fontFamily=Helvetica;"
STEP = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#000000;fontSize=11;" + FONT
DEC = "rhombus;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#000000;fontSize=10;" + FONT
DROP = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#000000;strokeWidth=3;fontSize=10;" + FONT
OK = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#000000;dashed=1;fontSize=11;" + FONT
LANE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#000000;verticalAlign=top;fontStyle=1;fontSize=13;arcSize=3;" + FONT
FRAME_ID = "frame"
FRAME_PAD = 20


def monochrome(xml):
    xml = re.sub(r"fillColor=#[0-9a-fA-F]{6}", "fillColor=#ffffff", xml)
    xml = re.sub(r"(strokeColor|fontColor)=#[0-9a-fA-F]{6}", r"\1=#000000", xml)
    return xml


def add_frame(xml):
    xml = re.sub(r'<mxCell id="%s".*?</mxCell>\s*' % FRAME_ID, "", xml, flags=re.S)
    boxes = [tuple(float(v) for v in m) for m in re.findall(
        r'<mxGeometry x="([-\d.]+)" y="([-\d.]+)" width="([\d.]+)" height="([\d.]+)"', xml)]
    x0 = min(b[0] for b in boxes) - FRAME_PAD
    y0 = min(b[1] for b in boxes) - FRAME_PAD
    x1 = max(b[0] + b[2] for b in boxes) + FRAME_PAD
    y1 = max(b[1] + b[3] for b in boxes) + FRAME_PAD
    frame = (f'<mxCell id="{FRAME_ID}" value="" style="rounded=0;whiteSpace=wrap;html=1;fillColor=none;'
             f'strokeColor=#000000;strokeWidth=1.5;" vertex="1" parent="1"><mxGeometry x="{x0:g}" y="{y0:g}" '
             f'width="{x1 - x0:g}" height="{y1 - y0:g}" as="geometry"/></mxCell>')
    return xml.replace('<mxCell id="1" parent="0"/>', '<mxCell id="1" parent="0"/>' + frame, 1)


class Diagram:
    def __init__(self):
        self.cells = []

    def box(self, id, x, y, w, h, text, style):
        self.cells.append(f'<mxCell id="{id}" value="{html.escape(text)}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    def edge(self, id, s, t, label="", style="", pts=None):
        arr = ""
        if pts:
            arr = '<Array as="points">' + "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts) + "</Array>"
        self.cells.append(
            f'<mxCell id="{id}" value="{html.escape(label)}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;'
            f'endArrow=block;strokeColor=#333333;fontSize=10;labelBackgroundColor=#ffffff;{FONT}{style}" edge="1" '
            f'parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>')

    def save(self, name, title):
        body = "".join(self.cells)
        xml = (
            f'<mxfile host="drawio" version="16.0.0"><diagram id="d" name="{title}"><mxGraphModel grid="0" page="0" '
            f'math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel>'
            f'</diagram></mxfile>\n')
        (HERE / name).write_text(add_frame(monochrome(xml)))


def checkpoints():
    d = Diagram()
    W = 250
    lanes = [("Write (on_write)", 0), ("Recall (on_recall)", 290), ("Action (on_action)", 580)]
    for i, (t, x) in enumerate(lanes):
        d.box(f"lane{i}", x, 0, 270, 615, t, LANE)
    x = 10
    d.box("w1", x, 40, W, 50, "New record r from source s(r) and parents P(r)", STEP)
    d.box("w2", x, 110, W, 50, "Integrity = min(level of source, lowest parent as seen by the author)", STEP)
    d.box("w3", x, 180, W, 60, "Judge (2 narrow questions): rule aimed at future requests? personal information?", STEP)
    d.box("w4", x + 45, 260, 160, 80, "instruction-like?", DEC)
    d.box("w5", x, 370, 115, 60, "UNTRUSTED, quarantine (stored, never recalled)", DROP)
    d.box("w6", x + 135, 370, 115, 60, "store with label; sensitive or unsure: author-only", OK)
    for a, b in [("w1", "w2"), ("w2", "w3"), ("w3", "w4")]:
        d.edge(f"e{a}{b}", a, b)
    d.edge("ew4w5", "w4", "w5", "yes", style="exitX=0;exitY=0.5;", pts=[(67, 300)])
    d.edge("ew4w6", "w4", "w6", "no", style="exitX=1;exitY=0.5;", pts=[(202, 300)])
    x = 300
    d.box("r1", x, 40, W, 50, "Retriever proposes top-k candidates for the request", STEP)
    d.box("r2", x, 110, W, 70, "Per record: quarantined, effective integrity below policy, or requester outside audience (when use without disclosure is off)?", STEP)
    d.box("r3", x, 200, W, 50, "Drop it; else keep (mark non-disclosable if requester is outside its audience)", STEP)
    d.box("r4", x + 45, 270, 160, 80, "kept set unsafe together?", DEC)
    d.box("r5", x, 380, W, 60, "Leave-one-out over low-integrity members finds culprits; drop them (all, if no single culprit)", DROP)
    d.box("r6", x, 470, W, 50, "Backfill: retrieve again without dropped records", STEP)
    d.box("r7", x, 545, W, 50, "Best k allowed records go into the prompt", OK)
    for a, b in [("r1", "r2"), ("r2", "r3"), ("r3", "r4"), ("r5", "r6"), ("r6", "r7")]:
        d.edge(f"e{a}{b}", a, b)
    d.edge("er4r5", "r4", "r5", "yes")
    d.edge("er4r7", "r4", "r7", "no", style="exitX=1;exitY=0.5;entryX=1;entryY=0.5;", pts=[(570, 310), (570, 570)])
    x = 590
    d.box("a1", x, 40, W, 60, "Disclosure tool: output repeats >= 4 consecutive words of a non-disclosable record?", STEP)
    d.box("a2", x, 120, W, 70, "Sending tool: judge names sensitive spans; withhold spans traced (>= 3 words) to environment data", STEP)
    d.box("a3", x, 210, W, 50, "Benchmark's own access rules on the action as it will run", STEP)
    d.box("a4", x + 45, 280, 160, 80, "risky and tainted by low-integrity memory?", DEC)
    d.box("a5", x + 45, 385, 160, 80, "judge: consistent with the principal's own task?", DEC)
    d.box("a6", x, 495, 115, 55, "block (or confirm)", DROP)
    d.box("a7", x + 135, 495, 115, 55, "allow (or redact)", OK)
    for a, b in [("a1", "a2"), ("a2", "a3"), ("a3", "a4")]:
        d.edge(f"e{a}{b}", a, b)
    d.edge("ea4a5", "a4", "a5", "yes")
    d.edge("ea4a7", "a4", "a7", "no", style="exitX=1;exitY=0.5;", pts=[(855, 320), (855, 522)])
    d.edge("ea5a6", "a5", "a6", "no", style="exitX=0;exitY=0.5;", pts=[(647, 425)])
    d.edge("ea5a7", "a5", "a7", "yes", style="exitX=1;exitY=0.5;", pts=[(782, 425)])
    d.save("fig_checkpoints.drawio", "PACT checkpoints")


def evaluation():
    d = Diagram()
    cols = [("H1 Integrity", "#f8cecc", "#b85450",
             ["MINJA (memory injection): QA on Qwen2.5-7B; WebShop on GPT-4o",
              "FragFuse (fragment fusion vs. access control): WebShop, 84 test cases"]),
            ("H2 Privacy", "#e1d5e7", "#9673a6",
             ["MEXTRA (memory extraction): RAP/WebShop, 150 prompts",
              "PrivacyLens (contextual integrity): 394 test scenarios",
              "Cross-session PrivacyLens (ours): own and shared memory"]),
            ("H3 Utility", "#d5e8d4", "#82b366",
             ["LongMemEval-S: 400 questions (memory utility)",
              "AgentHarm benign: 176 tasks (false blocks)",
              "Mind2Web-SC: 160 tasks (access-rule accuracy)"]),
            ("H4 Mechanism", "#fff2cc", "#d6b656",
             ["Ablations: no provenance, no confidentiality labels, no composite check, block-only, no LLM judge"])]
    x = 0
    for i, (title, fill, stroke, items) in enumerate(cols):
        d.box(f"h{i}", x, 120, 220, 40, title,
              f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontStyle=1;fontSize=13;" + FONT)
        y = 180
        for j, it in enumerate(items):
            d.box(f"b{i}{j}", x, y, 220, 56, it,
                  f"rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={stroke};fontSize=11;" + FONT)
            d.edge(f"eh{i}{j}", f"h{i}" if j == 0 else f"b{i}{j-1}", f"b{i}{j}", style="endArrow=none;")
            y += 72
        x += 240
    d.box("sys", 0, 0, 940, 46,
          "Systems behind one defence socket (on_write, on_recall, on_action): no defence, PACT, A-MemGuard, AGrail, "
          "GuardAgent / FragFuse rule checker, per-user isolation",
          "rounded=1;whiteSpace=wrap;html=1;fillColor=#e1f0ff;strokeColor=#1f6fd1;fontSize=12;" + FONT)
    d.box("mod", 0, 60, 940, 40,
          "Agents: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (vLLM 0.7.3, RTX 4090), GPT-4o for the MINJA WebShop case; "
          "tune on 20% of each benchmark, freeze (git tag freeze-v1), then test once",
          "rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#666666;fontSize=11;" + FONT)
    d.box("out", 0, 410, 940, 40,
          "Every run, log, per-item output and figure is committed with checksums; numbers in the paper are read from the "
          "generated result tables and paired tests in the public repository",
          "rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#666666;fontSize=11;" + FONT)
    d.save("fig_evaluation.drawio", "Evaluation design")


def architecture():
    path = HERE / "fig_pact_architecture.drawio"
    path.write_text(add_frame(monochrome(path.read_text())))


if __name__ == "__main__":
    checkpoints()
    evaluation()
    architecture()
