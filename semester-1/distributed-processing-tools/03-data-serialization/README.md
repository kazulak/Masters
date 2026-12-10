# Data serialization

> Part of [Distributed Processing Tools](../) · XDR and Protocol Buffers: the same student records, two encodings

## Why it matters

Two machines can disagree on byte order, word size and struct padding. Before any RPC can work,
both sides need an agreed, machine-independent way to write data down. Every RPC system has one:
XDR under Sun RPC, Protocol Buffers under gRPC.

## Core ideas

- **Interface description language:** you describe the data once (`.x` for XDR, `.proto` for
  protobuf) and a generator writes the encoding code (`rpcgen`, `protoc`).
- **XDR** is implicitly typed: big-endian, everything padded to 4 bytes, and the reader must know
  the schema to make sense of the bytes.
- **Protocol Buffers** are tagged: each field carries its number and wire type, so old readers can
  skip fields they do not know. That makes schema evolution possible.

## Hands-on

| Path | What it shows |
|---|---|
| `xdr/` | `studenci.x` schema, generated `studenci_xdr.c` and `studenci.h`, and `main.c` writing records to `studenci.dat` |
| `protobuf/` | `student.proto`, generated `student_pb2.py`, and `main.py` writing and reading the records |

```bash
# XDR (needs libtirpc)
cd xdr && gcc -I/usr/include/tirpc -o program main.c studenci_xdr.c -ltirpc && ./program

# Protocol Buffers
cd protobuf && pip install protobuf && python main.py
```

Regenerate the code with `rpcgen -c studenci.x` and `protoc --python_out=. student.proto`.

## Check yourself

1. Compare the size of the same record in both formats. Where does the difference come from?
2. Add a field to `student.proto`. Can the old `main.py` still read the new file? Why?
3. What would break in the XDR version if you added a field?

## Further reading

- RFC 4506, *XDR: External Data Representation Standard*
- Protocol Buffers encoding guide (protobuf.dev)
- M. Kleppmann, *Designing Data-Intensive Applications*, chapter 4
