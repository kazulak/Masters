# HTTP operations on the resources
| URI | GET | POST | PUT | PATCH | DELETE |
|-----|-----|------|-----|-------|--------|
| /api/v1/authors | list authors (paged) | add an author (idempotent) | X | X | X |
| /api/v1/authors/{id} | the author (ETag) | X | update (ETag) | partial update (idempotent, ETag) | delete (cascading) |
| /api/v1/books | list books (paged) | add a book (idempotent) | X | X | X |
| /api/v1/books/{id} | the book (ETag) | X | update (ETag) | partial update (idempotent, ETag) | delete |
| /api/v1/orders | list orders (paged) | create an order (idempotent) | X | X | X |
| /api/v1/orders/bulk | X | create several orders (idempotent) | X | X | X |
| /api/v1/orders/{id} | the order (ETag) | X | X | X | delete (returns the copies) |
| /api/v1/orders/{id}/return | X | X | X | return the order (idempotent, ETag) | X |
| /api/v1/orders/bulk-returned | X | X | X | X | delete returned orders |
| /api/v1/batch/bulk-update | X | update several books (idempotent) | X | X | X |
