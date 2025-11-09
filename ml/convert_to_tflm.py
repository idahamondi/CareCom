import argparse
from pathlib import Path


def bytes_to_c_array(data: bytes, array_name: str) -> str:
    hex_per_line = 12
    lines = []
    for i in range(0, len(data), hex_per_line):
        chunk = data[i:i+hex_per_line]
        line = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"  {line}")
    arr = ",\n".join(lines)
    return (
        f"#include <cstddef>\n"
        f"#include <cstdint>\n\n"
        f"extern const unsigned char {array_name}[] = {{\n{arr}\n}};\n"
        f"extern const int {array_name}_len = {len(data)};\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tflite", required=True, help="Path to .tflite file")
    parser.add_argument("--out", required=True, help="Output .cc file path")
    parser.add_argument("--array_name", default="g_gesture_model_data")
    args = parser.parse_args()

    tflite_path = Path(args.tflite)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = tflite_path.read_bytes()
    content = bytes_to_c_array(data, args.array_name)
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote {out_path} ({len(data)} bytes)")


if __name__ == "__main__":
    main()


