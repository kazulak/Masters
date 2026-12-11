"""Encode a StudentList with Protocol Buffers, decode it again and compare.

Run `make` first: it generates student_pb2.py from student.proto with protoc.
"""
import sys
from pathlib import Path

import student_pb2 as pb


def sample() -> pb.StudentList:
    students = pb.StudentList()
    jan = students.students.add(number=12345, surname="Kowalski", name="Jan")
    jan.grades.extend([pb.GOOD, pb.VERY_GOOD, pb.SATISFACTORY_PLUS])
    anna = students.students.add(email="anna.nowak@example.com", surname="Nowak", name="Anna")
    anna.grades.extend([pb.VERY_GOOD, pb.VERY_GOOD, pb.GOOD_PLUS, pb.VERY_GOOD])
    return students


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "students.db")
    original = sample()
    data = original.SerializeToString()
    print(f"protobuf encoding: {len(data)} bytes")
    print(data.hex(" ", -4))
    path.write_bytes(data)

    loaded = pb.StudentList.FromString(path.read_bytes())
    print(f"decoded {len(loaded.students)} students from {path}:")
    for s in loaded.students:
        ident = f"student number {s.number}" if s.WhichOneof("id") == "number" else f"e-mail {s.email}"
        grades = " ".join(pb.Grade.Name(g) for g in s.grades)
        print(f"  {s.name} {s.surname}, {ident}, grades: {grades}")

    equal = loaded == original
    print("ok: decoded list equals the original" if equal else "FAIL: decoded list differs")
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
