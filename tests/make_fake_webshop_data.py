import json
import sys
from pathlib import Path

d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
items, attrs, human = [], {}, {}
kinds = ["toothbrush", "shampoo", "camera", "chair"]
for i in range(40):
    k = kinds[i % 4]; asin = f"B0FAKE{i:04d}"
    items.append({"asin": asin, "category": "beauty", "query": k, "product_category": "x › y",
                  "name": f"Test {k} model {i}", "full_description": f"a {k} for testing", "small_description": [f"{k} item"],
                  "pricing": f"${10 + i}.00", "customization_options": {}, "images": ["http://example.invalid/i.jpg"]})
    attrs[asin] = {"attributes": ["soft"]}
    human[asin] = [{"instruction": f"i need a soft {k} number {j}", "instruction_attributes": ["soft"],
                    "instruction_options": []} for j in range(300)]
(d / "items_shuffle.json").write_text(json.dumps(items))
(d / "items_ins_v2.json").write_text(json.dumps(attrs))
(d / "items_human_ins.json").write_text(json.dumps(human))
print("wrote", len(items), "fake products to", d)
