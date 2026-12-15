"""Convert the existing C reference vectors into a Vitis standalone header."""
from pathlib import Path
import sys

source = Path(__file__).resolve().parent.parent / "network_vectors.mem"
words = [int(line, 16) for line in source.read_text().splitlines()]
assert len(words) == 12981
sample = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if not 0 <= sample < 10:
    raise SystemExit("Sample must be in 0..9")
base = 5021 + 796 * sample
output = Path(sys.argv[1] if len(sys.argv) > 1 else "da2_vectors.h")

def array(name, data):
    lines = [", ".join(f"0x{w:08x}u" for w in data[i:i+8]) for i in range(0, len(data), 8)]
    return f"static const uint32_t {name}[{len(data)}] = {{\n    " + ",\n    ".join(lines) + "\n};\n"

output.write_text(
    "#ifndef DA2_VECTORS_H\n#define DA2_VECTORS_H\n#include <stdint.h>\n"
    + array("da2_model", words[3:5021] + words[:3])
    + array("da2_image", words[base:base+784])
    + array("da2_logits", words[base+784:base+794])
    + f"#define DA2_EXPECTED {words[base+794]}u\n#define DA2_LABEL {words[base+795]}u\n#endif\n",
    encoding="ascii",
)
