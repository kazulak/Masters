The meaning of the HTTP operations, and the data formats
Below is a description of each resource, the meaning of the HTTP operations it supports, and the input and output data formats.

Resource: /authors
Represents the collection of all authors in the system.

GET /api/v1/authors
Meaning: returns the list of all authors.
Input: none.
Output: a JSON object with the list of authors and their total number.
JSON
```
{
  "data": [
    {
      "id": "c3d4e5f6-a1b2-...",
      "name": "J.R.R. Tolkien",
      "bio": "British author, philologist, and professor",
      "birth_year": 1892,
      "created_at": "2025-06-12T13:30:00.123456",
      "updated_at": "2025-06-12T13:30:00.123456",
      "etag": "a1b2c3d4e5f6a7b8"
    }
  ],
  "total": 1
}
```
POST /api/v1/authors
Meaning: creates a new author in the system.
Input: a JSON object with the author's data. The name field is required; bio and birth_year are optional.
JSON
```
{
  "name": "George Orwell",
  "bio": "English novelist, essayist, journalist and critic.",
  "birth_year": 1903
}
```
Output: the full object of the new author, including the fields the server generates (id, created_at, updated_at, etag).
Resource: /authors/{id}
Represents a single author, identified by a unique id.

GET /api/v1/authors/{id}
Meaning: returns the details of one author.
Input: author_id in the URL path.
Output: a JSON object with the author's data. The response also carries an ETag header with the resource's current version.
PUT /api/v1/authors/{id}
Meaning: a full update (replacement) of an existing author. All required fields must be provided.
Input: author_id in the URL path and a JSON object with the author's complete new data.
Output: the updated author object.
PATCH /api/v1/authors/{id}
Meaning: a partial update of an existing author. Only the fields provided in the request body change.
Input: author_id in the URL path and a JSON object with the fields to change.
Output: the updated author object.
DELETE /api/v1/authors/{id}
Meaning: deletes the author from the system.
Input: author_id in the URL path.
Output: no response body (status 204 No Content).
Resource: /books
Represents the collection of all books in the system.

GET /api/v1/books
Meaning: returns the list of books, paged.
Input: optional query parameters ?page= (page number) and ?limit= (results per page).
Output: a JSON object with the list of books (data) and the paging metadata (pagination).
JSON
```
{
  "data": [
    {
      "id": "1",
      "title": "The Hobbit",
      "author_id": "c3d4e5f6-a1b2-...",
      "author_name": "J.R.R. Tolkien",
      "copies": 5,
      "etag": "b2c3d4e5f6a7b8c9",
      "..."
    }
  ],
  "pagination": {
    "current_page": 1,
    "per_page": 10,
    "total_items": 16,
    "total_pages": 2,
    "has_next": true,
    "has_previous": false
  }
}
```
POST /api/v1/books
Meaning: creates a new book in the system. The author with the given author_id must exist.
Input: a JSON object with the book's data. title and author_id are required; copies, isbn and publication_year are among the optional fields.
Output: the full object of the new book.
Resource: /books/{id}
Represents a single book, protected from the "lost update" problem by an ETag.

GET /api/v1/books/{id}
Meaning: returns the details of one book.
Input: book_id in the URL path.
Output: a JSON object with the book's data and an ETag header with its current version.
PUT /api/v1/books/{id}
Meaning: a full, conditional update of a book. It prevents overwriting changes if another client modified the resource in the meantime.
Input: book_id in the URL path, an If-Match header with the current ETag value, and a JSON object with the book's complete data.
Output: the updated book object. If the ETag does not match, the server returns 412 Precondition Failed.
PATCH /api/v1/books/{id}
Meaning: a partial, conditional update of a book.
Input: book_id in the URL path, an optional If-Match header, and a JSON object with the fields to change.
Output: the updated book object.
DELETE /api/v1/books/{id}
Meaning: a conditional delete of a book.
Input: book_id in the URL path, an optional If-Match header.
Output: no response body (status 204 No Content).
Resource: /orders
Represents the collection of orders, with a mechanism that eliminates duplicates.

GET /api/v1/orders
Meaning: returns the list of all placed orders.
Input: none.
Output: a JSON object with the list of all order objects.
POST /api/v1/orders
Meaning: creates a new order idempotently ("exactly once"). Sending the same request again with the same key does not create another order.
Input: a JSON object with the order's data, and an Idempotency-Key header with a unique value identifying the request.
JSON

// Header: Idempotency-Key: "unique-key-12345"
// Body:
```
{
  "bookId": "1",
  "quantity": 2
}
```
Output: the new order object. For a duplicate, the original response is returned.
Resource: /bulk-update
A controller resource that performs an operation on many other resources atomically.

POST /api/v1/bulk-update
Meaning: updates many books in one operation.
Input: a JSON object with a list of book ids (bookIds) and a dictionary of the changes to make (updates).
JSON
```
{
  "bookIds": ["1", "2", "999"],
  "updates": {
    "copies": 0,
    "status": "out_of_stock"
  }
}
```
Output: a JSON object summarising the operation, with the list of updated books (updated) and the list of ids that were not found (notFound).
