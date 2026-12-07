# REST and resource-oriented design

> Part of [Internet Technologies](../) · a library API that takes HTTP semantics seriously

## Why it matters

Most "REST APIs" are RPC over HTTP with JSON. REST proper is a set of constraints that make
HTTP's own machinery (caching, conditional requests, idempotent methods, links) work for you. The
two problems it solves best are the ones the project targets: **lost updates** and **duplicate
POSTs**.

## Core ideas

- **Resources and representations:** a URI names a thing (`/api/v1/books/42`); JSON is one
  representation of it. Collections are resources too.
- **Method semantics:** `GET` is safe; `PUT` and `DELETE` are idempotent; `POST` is neither, and
  `PATCH` is not idempotent in general.
- **Lost update:** two clients `GET` the same book, both `PUT` a change, the second silently
  overwrites the first. The fix is optimistic concurrency: the server sends an `ETag`, the client
  sends it back in `If-Match`, and a stale write gets `412 Precondition Failed`.
- **Exactly-once POST:** a retried `POST /orders` must not create two orders. The client sends an
  `Idempotency-Key`; the server stores the first response for that key and replays it.
- **Pagination and links:** `?page=&limit=` with `next` and `prev` links, so clients follow links
  instead of building URIs.
- **Controller resources** (`/batch/bulk-update`) for operations that change many resources at once.

```mermaid
sequenceDiagram
    participant A as Client A
    participant S as API
    participant B as Client B
    A->>S: GET /books/42
    S-->>A: 200, ETag "v1"
    B->>S: GET /books/42
    S-->>B: 200, ETag "v1"
    A->>S: PUT /books/42, If-Match "v1"
    S-->>A: 200, ETag "v2"
    B->>S: PUT /books/42, If-Match "v1"
    S-->>B: 412 Precondition Failed
```

## Hands-on

[`library-api/`](library-api/) is the semester project: Flask, in-memory data, with planning notes in
Polish under `docs/`.

| Path | What it is |
|---|---|
| `library-api/app/authors.py`, `books.py` | collections and items with paging, `ETag` and conditional updates |
| `library-api/app/orders.py` | orders with `Idempotency-Key`, returns and bulk operations |
| `library-api/app/batch.py` | a controller resource for bulk updates |
| `library-api/app/utils.py` | the ETag precondition (`412`, `428`) and `@idempotent` decorators, paging and error helpers |
| `library-api/postman/` | a Postman collection that exercises every endpoint |

```bash
pip install flask
cd library-api && python run.py      # http://localhost:5000/api/v1/books
```

## Check yourself

1. Reproduce the lost update with two `curl` sessions, then show the `412`.
2. Where is the idempotency cache kept, and what happens to it when the server restarts? What would
   a production version use?
3. Why is `PATCH` not idempotent in general? Give a `PATCH` body that is.

## Further reading

- R. T. Fielding, *Architectural Styles and the Design of Network-based Software Architectures*, 2000, chapter 5
- L. Richardson, S. Ruby, *RESTful Web Services*, O'Reilly, 2008
- RFC 9110 (HTTP semantics, conditional requests); IETF draft *The Idempotency-Key HTTP Header Field*
