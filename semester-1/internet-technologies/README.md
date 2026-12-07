# Internet Technologies for Distributed Processing

> Technologie internetowe w przetwarzaniu rozproszonym (TI) · semester 1 · 3 ECTS · 15 h lecture, 30 h lab

## What it covers

The web as a platform for distributed processing: HTML5 APIs that run in the browser (workers, storage, WebSocket), the XML and SOAP world of SOA, and REST as an architectural style done properly. It ends with asynchronous servers in Python. The two lab projects were a WebSocket application and a REST service.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | HTML5 web APIs | Web Workers, Web Storage, Service Workers, Canvas |
| 02 | XML and XSLT | XML Infoset, XSL transformations, XSL-FO |
| 03 | [WebSocket](03-websocket/) | the upgrade handshake, frames, a real-time two-player game |
| 04 | SOA, SOAP and WSDL | services, ESB, WS-* standards |
| 05 | [REST and resource-oriented design](05-rest-and-resource-oriented-design/) | resources, representations, HTTP semantics, idempotency, hypermedia |
| 06 | Asynchronous servers in Python | generators, coroutines, asyncio, Tornado |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

- Project 1, WebSocket: a two-player Pong game with server-side game state: [03-websocket](03-websocket/).
- Project 2, REST: a library API in Flask with authors, books, orders and batch operations: [05-rest-and-resource-oriented-design](05-rest-and-resource-oriented-design/).

## Related

- [Distributed Processing Tools: RPC](../distributed-processing-tools/04-remote-procedure-call/): REST vs RPC

## Resources

- L. Richardson, S. Ruby, *RESTful Web Services*, O'Reilly, 2008
- R. T. Fielding, *Architectural Styles and the Design of Network-based Software Architectures*, PhD thesis, 2000, chapter 5
- RFC 6455 (WebSocket), RFC 9110 (HTTP semantics)
- MDN Web Docs for the HTML5 APIs

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code TI.
