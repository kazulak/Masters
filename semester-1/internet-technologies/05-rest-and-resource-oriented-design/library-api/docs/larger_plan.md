# HEADER
# HTTP operations on the resources

| URI | GET | POST | PUT | PATCH | DELETE |
|-----|-----|------|-----|-------|--------|
| `/authors` | list authors / paging | add an author | X | X | X |
| `/authors/{id}` | the author | X | update | partial update | delete the author |
| `/books` | list books / paging | add a book | X | X | X |
| `/books/{id}` | the book | X | update (ETag) | partial update (ETag) | delete the book |
| `/books/{id}/reviews` | list reviews | add a review | X | X | X |
| `/books/{id}/reviews/{rid}` | the review | X | update the review | partial update | delete the review |
| `/users` | list users | register a user | X | X | X |
| `/users/{id}` | the user | X | update | partial update | close the account |
| `/users/{id}/loans` | list loans | X | X | X | X |
| `/loans` | list loans | borrow a book | X | X | X |
| `/loans/{id}` | the loan | X | renew/return (ETag) | partial renew/return | cancel the loan |
| `/orders` | list orders | place an order (Idempotency-Key) | X | X | X |
| `/orders/{id}` | the order | X | X | X | cancel the order |
| `/batch-operations/bulk-loan` | X | bulk loan | X | X | X |
| `/batch-operations/bulk-return` | X | bulk return | X | X | X |
| `/batch-operations/inventory-update` | X | inventory update | X | X | X |
# HEADER
# REST project plan: a library management system

## 1. Application concept

**Topic:** a digital library management system
**Rationale:** the topic is intuitive, gives a natural resource hierarchy, and allows all the required REST features.

## 2. Technology

### Backend framework
Python + Flask/FastAPI

### Database
**Recommendation: MongoDB (with the Mongoose ODM)**
- NoSQL fits JSON well
- Flexible schemas
- Easy paging

## 3. Resource hierarchy

```
/api/v1/
├── /books                    # Book collection
│   ├── /{bookId}            # One book
│   ├── /{bookId}/reviews    # The book's reviews
│   └── /{bookId}/reviews/{reviewId}  # One review
├── /authors                 # Author collection
│   └── /{authorId}          # One author
├── /users                   # User collection
│   ├── /{userId}            # One user
│   └── /{userId}/loans      # The user's loans
├── /loans                   # Loan collection
│   └── /{loanId}            # One loan
├── /orders                  # Orders (POST exactly once)
│   └── /{orderId}           # One order
└── /batch-operations        # Controller for batch operations
    ├── /bulk-return         # Return several books
    └── /bulk-loan           # Borrow several books
```

## 4. Implementing the REST requirements

### 4.1 Simple CRUD resources
**Resource: `/authors/{authorId}`**
- GET - get the author
- POST - create an author (on the /authors collection)
- PUT - update the author
- DELETE - delete the author

### 4.2 Paged collection resources
**Resource: `/books`**
```
GET /books?page=1&limit=10&sort=title&order=asc&author=Tolkien
Response:
{
  "data": [...],
  "pagination": {
    "page": 1,
    "limit": 10,
    "total": 150,
    "totalPages": 15,
    "hasNext": true,
    "hasPrev": false
  }
}
```

### 4.3 Conditional update (the lost update problem)
**Resource: `/books/{bookId}`**
```
PUT /books/123
Headers:
  If-Match: "etag-value-12345"
  Content-Type: application/json

Body:
{
  "title": "Updated Title",
  "availableCopies": 5
}
```
- Returns 412 Precondition Failed if the ETag does not match
- Returns 200 and a new ETag on success

### 4.4 POST exactly once
**Resource: `/orders`**
```
POST /orders
Headers:
  Idempotency-Key: "unique-client-key-12345"
  Content-Type: application/json

Body:
{
  "userId": "user123",
  "bookIds": ["book1", "book2"],
  "type": "loan"
}
```
- The server remembers the Idempotency-Key
- A repeated request with the same key returns the same result
- Keys expire after 24 h

### 4.5 Controller resources
**Resource: `/batch-operations/bulk-return`**
```
POST /batch-operations/bulk-return
Content-Type: application/json

{
  "loanIds": ["loan1", "loan2", "loan3"],
  "returnDate": "2025-06-10T10:00:00Z"
}
```
- Updates all the loans atomically
- Updates the books' availability
- Records the operation in a history

## 5. Data formats

### 5.1 Book
```json
{
  "id": "book123",
  "title": "The Lord of the Rings",
  "authors": ["author1", "author2"],
  "isbn": "978-83-7469-000-0",
  "publishYear": 1954,
  "genre": ["fantasy", "adventure"],
  "totalCopies": 10,
  "availableCopies": 7,
  "description": "Book description...",
  "createdAt": "2025-01-01T00:00:00Z",
  "updatedAt": "2025-06-10T10:00:00Z",
  "etag": "abc123def456"
}
```

### 5.2 Author
```json
{
  "id": "author1",
  "firstName": "John",
  "lastName": "Tolkien",
  "dateOfBirth": "1892-01-03",
  "nationality": "British",
  "biography": "Author biography...",
  "createdAt": "2025-01-01T00:00:00Z",
  "updatedAt": "2025-06-10T10:00:00Z",
  "etag": "xyz789abc123"
}
```

### 5.3 User
```json
{
  "id": "user123",
  "email": "user@example.com",
  "firstName": "Jan",
  "lastName": "Kowalski",
  "registrationDate": "2025-01-01T00:00:00Z",
  "isActive": true,
  "maxLoans": 5,
  "currentLoans": 2,
  "etag": "user456def789"
}
```

### 5.4 Loan
```json
{
  "id": "loan123",
  "userId": "user123",
  "bookId": "book123",
  "loanDate": "2025-06-01T10:00:00Z",
  "dueDate": "2025-06-15T23:59:59Z",
  "returnDate": null,
  "status": "active",
  "renewalCount": 0,
  "maxRenewals": 3,
  "etag": "loan789ghi012"
}
```

## 6. HTTP response codes

| Code | Meaning | When to use it |
|-----|-----------|--------------|
| 200 | OK | GET, PUT succeeded |
| 201 | Created | POST succeeded (created) |
| 204 | No Content | DELETE succeeded |
| 400 | Bad Request | Invalid input |
| 401 | Unauthorized | Not authenticated |
| 403 | Forbidden | Not allowed |
| 404 | Not Found | The resource does not exist |
| 409 | Conflict | Business conflict |
| 412 | Precondition Failed | Wrong ETag |
| 422 | Unprocessable Entity | Validation errors |
| 429 | Too Many Requests | Rate limiting |
| 500 | Internal Server Error | Server error |

## 7. Project structure

```
library-rest-api/
├── src/
│   ├── controllers/
│   │   ├── books.py
│   │   ├── authors.py
│   │   ├── users.py
│   │   ├── loans.py
│   │   └── batch-operations.py
│   ├── models/
│   │   ├── Book.py
│   │   ├── Author.py
│   │   ├── User.py
│   │   └── Loan.py
│   ├── middleware/
│   │   ├── auth.py
│   │   ├── validation.py
│   │   ├── etag.py
│   │   └── idempotency.py
│   ├── routes/
│   │   └── api.py
│   ├── utils/
│   │   ├── pagination.py
│   │   └── errors.py
│   └── app.py
├── tests/
├── docs/
├── package.json
└── README.md
```

## 8. Sample test scenarios

### 8.1 CRUD on an author
1. POST /authors (create)
2. GET /authors/{id} (read)
3. PUT /authors/{id} (update)
4. DELETE /authors/{id} (delete)

### 8.2 Paging books
1. GET /books?page=1&limit=5
2. GET /books?page=2&limit=5
3. Check the next/prev links

### 8.3 Lost update prevention
1. GET /books/{id} (get the ETag)
2. PUT with the right ETag (success)
3. PUT with a stale ETag (412 error)

### 8.4 Idempotency
1. POST /orders with an Idempotency-Key
2. The same POST again with the same key
3. Check that the response is identical

### 8.5 Batch operations
1. POST /batch-operations/bulk-loan
2. Check that the operation is atomic
3. Test the rollback on an error

## 9. Implementation plan

### Phase 1: setup
- Set up Python + FastAPI
- Connect MongoDB
- The basic project structure

### Phase 2: models and CRUD
- Data models (Mongoose)
- Basic CRUD operations
- Data validation

### Phase 3: REST features
- Paging
- ETags and conditional updates
- Idempotency
- Batch operations

### Phase 4: tests and documentation
- Testing in Postman
- API documentation
- Presentation

## 10. Presenting the project

### Demonstration tools:
1. **Postman collection** - prepared requests
2. **curl scripts** - command-line examples
3. **Simple HTML client** - a basic interface (optional)

### Presentation scenario:
1. CRUD on authors
2. Paging the book collection
3. The lost update problem
4. POST exactly once
5. A batch operation on loans

This plan implements all the project requirements while keeping the assignment educational.
# HEADER
# REST service design: a library management system

## 1. Resource hierarchy

### 1.1 Hierarchical structure

```
/api/v1/
├── /authors                              # Author collection
│   └── /{authorId}                       # One author
├── /books                                # Book collection
│   ├── /{bookId}                         # One book
│   └── /{bookId}/reviews                 # The book's reviews
│       └── /{reviewId}                   # One review
├── /users                                # User collection
│   ├── /{userId}                         # One user
│   └── /{userId}/loans                   # The user's loans
├── /loans                                # All loans
│   └── /{loanId}                         # One loan
├── /orders                               # Order collection (POST exactly once)
│   └── /{orderId}                        # One order
└── /batch-operations                     # Batch controllers
    ├── /bulk-loan                        # Bulk loan controller
    ├── /bulk-return                      # Bulk return controller
    └── /inventory-update                 # Inventory update controller
```

### 1.2 Relations between resources

| Parent resource | Child resource | Relation | Description |
|-----------------|-----------------|-------------|------|
| /books | /books/{id}/reviews | 1:N | A book can have many reviews |
| /users | /users/{id}/loans | 1:N | A user can have many loans |
| /authors | /books | N:M | An author can write many books, and a book can have many authors |
| /users | /loans | 1:N | A user can have many loans |
| /books | /loans | 1:N | A book can be borrowed many times |

## 2. HTTP operations on the resources

### 2.1 Author collection (/authors)

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /authors | List authors | 200 | Returns a paged list of authors, with filtering |
| POST | /authors | Create an author | 201, 400, 409, 422 | Creates a new author in the system |
| HEAD | /authors | Collection metadata | 200 | Returns headers without a body (number of authors, collection ETag) |

### 2.2 One author (/authors/{authorId})

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /authors/{id} | Get the author | 200, 404 | Returns the author's details |
| PUT | /authors/{id} | Update the author | 200, 400, 404, 412, 422 | Full update of the author, with an ETag |
| PATCH | /authors/{id} | Partial update | 200, 400, 404, 412, 422 | Updates the chosen fields |
| DELETE | /authors/{id} | Delete the author | 204, 404, 409 | Deletes the author (if no books refer to them) |
| HEAD | /authors/{id} | Author metadata | 200, 404 | Returns the headers, with the ETag for validation |

### 2.3 Book collection (/books)

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /books | List books | 200 | A paged list, with filtering and sorting |
| POST | /books | Create a book | 201, 400, 409, 422 | Adds a book to the catalogue |
| HEAD | /books | Collection metadata | 200 | The number of books and the collection's metadata |

### 2.4 One book (/books/{bookId})

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /books/{id} | Get the book | 200, 404 | The book's details, with availability |
| PUT | /books/{id} | Update the book | 200, 400, 404, 412, 422 | Full update with ETag validation (lost update prevention) |
| PATCH | /books/{id} | Partial update | 200, 400, 404, 412, 422 | Updates the chosen fields (for example availability) |
| DELETE | /books/{id} | Delete the book | 204, 404, 409 | Deletes the book (if it is not on loan) |
| HEAD | /books/{id} | Book metadata | 200, 404 | The ETag, for concurrency checks |

### 2.5 Review collection (/books/{bookId}/reviews)

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /books/{id}/reviews | Get the book's reviews | 200, 404 | The reviews of one book |
| POST | /books/{id}/reviews | Add a review | 201, 400, 404, 409, 422 | A new review (one review per user) |

### 2.6 One review (/books/{bookId}/reviews/{reviewId})

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /books/{bookId}/reviews/{reviewId} | Get the review | 200, 404 | The review's details |
| PUT | /books/{bookId}/reviews/{reviewId} | Update the review | 200, 400, 403, 404, 412 | Its author can update the review |
| DELETE | /books/{bookId}/reviews/{reviewId} | Delete the review | 204, 403, 404 | Its author can delete the review |

### 2.7 User collection (/users)

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /users | List users | 200 | A paged list of users (admin) |
| POST | /users | Register a user | 201, 400, 409, 422 | Registers a new user |

### 2.8 One user (/users/{userId})

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /users/{id} | Get the user | 200, 403, 404 | The user's profile (their own, or for an admin) |
| PUT | /users/{id} | Update the user | 200, 400, 403, 404, 412 | Profile update with an ETag |
| PATCH | /users/{id} | Partial update | 200, 400, 403, 404, 412 | Changes chosen profile fields |
| DELETE | /users/{id} | Delete the account | 204, 403, 404, 409 | Deactivates the account (if it has no active loans) |

### 2.9 The user's loans (/users/{userId}/loans)

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /users/{id}/loans | Get the user's loans | 200, 403, 404 | The user's loan history |

### 2.10 Loan collection (/loans)

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /loans | List all loans | 200 | A paged list of loans (admin) |
| POST | /loans | Create a loan | 201, 400, 409, 422 | Borrows a book |

### 2.11 One loan (/loans/{loanId})

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /loans/{id} | Get the loan | 200, 403, 404 | The loan's details |
| PUT | /loans/{id} | Update the loan | 200, 400, 403, 404, 412 | Renew or return, with an ETag |
| PATCH | /loans/{id} | Partial update | 200, 400, 403, 404, 412 | Changes the status or the return date |
| DELETE | /loans/{id} | Cancel the loan | 204, 403, 404, 409 | Cancels it (only if it has not started) |

### 2.12 Order collection (/orders) - POST exactly once

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /orders | List orders | 200 | A list of orders, with filtering |
| POST | /orders | Create an order | 201, 400, 409, 422 | A new order, with an Idempotency-Key |

### 2.13 One order (/orders/{orderId})

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| GET | /orders/{id} | Get the order's status | 200, 404 | The order's processing status |
| DELETE | /orders/{id} | Cancel the order | 204, 404, 409 | Cancels it (only while it is in progress) |

### 2.14 Batch operation controllers

| HTTP method | Endpoint | Meaning | Response codes | Description |
|-------------|----------|-----------|----------------|------|
| POST | /batch-operations/bulk-loan | Bulk loan | 200, 400, 422 | Borrows several books atomically |
| POST | /batch-operations/bulk-return | Bulk return | 200, 400, 422 | Returns several books atomically |
| POST | /batch-operations/inventory-update | Inventory update | 200, 400, 422 | Updates availability atomically |

## 3. Formaty Danych

### 3.1 Autor (Author)

#### Wejście (POST/PUT):
```json
{
  "firstName": "John Ronald Reuel",
  "lastName": "Tolkien",
  "dateOfBirth": "1892-01-03",
  "dateOfDeath": "1973-09-02",
  "nationality": "British",
  "biography": "Brytyjski filolog, językoznawca i pisarz...",
  "website": "https://www.tolkiensociety.org"
}
```

#### Wyjście (GET):
```json
{
  "id": "author_507f1f77bcf86cd799439011",
  "firstName": "John Ronald Reuel",
  "lastName": "Tolkien",
  "fullName": "John Ronald Reuel Tolkien",
  "dateOfBirth": "1892-01-03",
  "dateOfDeath": "1973-09-02",
  "nationality": "British",
  "biography": "Brytyjski filolog, językoznawca i pisarz...",
  "website": "https://www.tolkiensociety.org",
  "booksCount": 15,
  "createdAt": "2025-01-01T10:00:00.000Z",
  "updatedAt": "2025-06-10T15:30:00.000Z",
  "etag": "\"507f1f77bcf86cd799439011-1736515800000\"",
  "_links": {
    "self": "/api/v1/authors/507f1f77bcf86cd799439011",
    "books": "/api/v1/books?author=507f1f77bcf86cd799439011"
  }
}
```

#### Częściowa aktualizacja (PATCH):
```json
{
  "biography": "Zaktualizowana biografia autora...",
  "website": "https://new-website.com"
}
```

### 3.2 Książka (Book)

#### Wejście (POST/PUT):
```json
{
  "title": "Władca Pierścieni: Drużyna Pierścienia",
  "originalTitle": "The Lord of the Rings: The Fellowship of the Ring",
  "authors": ["507f1f77bcf86cd799439011"],
  "isbn": "978-83-7469-123-4",
  "publishYear": 1954,
  "publisher": "Wydawnictwo Amber",
  "pages": 635,
  "language": "pl",
  "genres": ["fantasy", "adventure", "classic"],
  "description": "Pierwsza część trylogii Władca Pierścieni...",
  "totalCopies": 10,
  "availableCopies": 7,
  "price": 45.99,
  "coverImage": "https://example.com/covers/lotr1.jpg"
}
```

#### Wyjście (GET):
```json
{
  "id": "book_507f1f77bcf86cd799439012",
  "title": "Władca Pierścieni: Drużyna Pierścienia",
  "originalTitle": "The Lord of the Rings: The Fellowship of the Ring",
  "authors": [
    {
      "id": "507f1f77bcf86cd799439011",
      "fullName": "John Ronald Reuel Tolkien"
    }
  ],
  "isbn": "978-83-7469-123-4",
  "publishYear": 1954,
  "publisher": "Wydawnictwo Amber",
  "pages": 635,
  "language": "pl",
  "genres": ["fantasy", "adventure", "classic"],
  "description": "Pierwsza część trylogii Władca Pierścieni...",
  "totalCopies": 10,
  "availableCopies": 7,
  "price": 45.99,
  "currency": "PLN",
  "coverImage": "https://example.com/covers/lotr1.jpg",
  "averageRating": 4.8,
  "reviewsCount": 156,
  "status": "available",
  "createdAt": "2025-01-01T10:00:00.000Z",
  "updatedAt": "2025-06-10T15:30:00.000Z",
  "etag": "\"507f1f77bcf86cd799439012-1736515800000\"",
  "_links": {
    "self": "/api/v1/books/507f1f77bcf86cd799439012",
    "reviews": "/api/v1/books/507f1f77bcf86cd799439012/reviews",
    "authors": [
      "/api/v1/authors/507f1f77bcf86cd799439011"
    ]
  }
}
```

### 3.3 Użytkownik (User)

#### Wejście (POST):
```json
{
  "email": "jan.kowalski@example.com",
  "password": "SecurePassword123!",
  "firstName": "Jan",
  "lastName": "Kowalski",
  "dateOfBirth": "1990-05-15",
  "phone": "+48123456789",
  "address": {
    "street": "ul. Przykładowa 123",
    "city": "Warszawa",
    "postalCode": "00-001",
    "country": "Poland"
  }
}
```

#### Wyjście (GET):
```json
{
  "id": "user_507f1f77bcf86cd799439013",
  "email": "jan.kowalski@example.com",
  "firstName": "Jan",
  "lastName": "Kowalski",
  "fullName": "Jan Kowalski",
  "dateOfBirth": "1990-05-15",
  "phone": "+48123456789",
  "address": {
    "street": "ul. Przykładowa 123",
    "city": "Warszawa",
    "postalCode": "00-001",
    "country": "Poland"
  },
  "registrationDate": "2025-01-01T10:00:00.000Z",
  "lastLoginDate": "2025-06-10T08:30:00.000Z",
  "isActive": true,
  "role": "user",
  "maxLoans": 5,
  "currentLoansCount": 2,
  "totalLoansCount": 47,
  "penaltyPoints": 0,
  "createdAt": "2025-01-01T10:00:00.000Z",
  "updatedAt": "2025-06-10T15:30:00.000Z",
  "etag": "\"507f1f77bcf86cd799439013-1736515800000\"",
  "_links": {
    "self": "/api/v1/users/507f1f77bcf86cd799439013",
    "loans": "/api/v1/users/507f1f77bcf86cd799439013/loans"
  }
}
```

### 3.4 Wypożyczenie (Loan)

#### Wejście (POST):
```json
{
  "userId": "507f1f77bcf86cd799439013",
  "bookId": "507f1f77bcf86cd799439012",
  "loanDuration": 14
}
```

#### Wyjście (GET):
```json
{
  "id": "loan_507f1f77bcf86cd799439014",
  "userId": "507f1f77bcf86cd799439013",
  "bookId": "507f1f77bcf86cd799439012",
  "user": {
    "id": "507f1f77bcf86cd799439013",
    "fullName": "Jan Kowalski",
    "email": "jan.kowalski@example.com"
  },
  "book": {
    "id": "507f1f77bcf86cd799439012",
    "title": "Władca Pierścieni: Drużyna Pierścienia",
    "authors": ["John Ronald Reuel Tolkien"],
    "isbn": "978-83-7469-123-4"
  },
  "loanDate": "2025-06-01T10:00:00.000Z",
  "dueDate": "2025-06-15T23:59:59.999Z",
  "returnDate": null,
  "status": "active",
  "renewalCount": 0,
  "maxRenewals": 3,
  "penaltyAmount": 0.0,
  "currency": "PLN",
  "notes": "",
  "createdAt": "2025-06-01T10:00:00.000Z",
  "updatedAt": "2025-06-10T15:30:00.000Z",
  "etag": "\"507f1f77bcf86cd799439014-1736515800000\"",
  "_links": {
    "self": "/api/v1/loans/507f1f77bcf86cd799439014",
    "user": "/api/v1/users/507f1f77bcf86cd799439013",
    "book": "/api/v1/books/507f1f77bcf86cd799439012"
  }
}
```

### 3.5 Recenzja (Review)

#### Wejście (POST):
```json
{
  "userId": "507f1f77bcf86cd799439013",
  "rating": 5,
  "title": "Wspaniała książka!",
  "content": "Jedna z najlepszych książek fantasy jakie czytałem...",
  "isRecommended": true
}
```

#### Wyjście (GET):
```json
{
  "id": "review_507f1f77bcf86cd799439015",
  "bookId": "507f1f77bcf86cd799439012",
  "userId": "507f1f77bcf86cd799439013",
  "user": {
    "id": "507f1f77bcf86cd799439013",
    "fullName": "Jan Kowalski"
  },
  "rating": 5,
  "title": "Wspaniała książka!",
  "content": "Jedna z najlepszych książek fantasy jakie czytałem...",
  "isRecommended": true,
  "helpfulVotes": 12,
  "totalVotes": 15,
  "createdAt": "2025-06-05T14:20:00.000Z",
  "updatedAt": "2025-06-10T15:30:00.000Z",
  "etag": "\"507f1f77bcf86cd799439015-1736515800000\"",
  "_links": {
    "self": "/api/v1/books/507f1f77bcf86cd799439012/reviews/507f1f77bcf86cd799439015",
    "book": "/api/v1/books/507f1f77bcf86cd799439012",
    "user": "/api/v1/users/507f1f77bcf86cd799439013"
  }
}
```

### 3.6 Zlecenie (Order) - POST Once Exactly

#### Wejście (POST):
```json
{
  "type": "bulk_loan",
  "userId": "507f1f77bcf86cd799439013",
  "bookIds": [
    "507f1f77bcf86cd799439012",
    "507f1f77bcf86cd799439016",
    "507f1f77bcf86cd799439017"
  ],
  "loanDuration": 14,
  "notes": "Wypożyczenie na wakacje"
}
```

#### Wyjście (GET):
```json
{
  "id": "order_507f1f77bcf86cd799439018",
  "type": "bulk_loan",
  "userId": "507f1f77bcf86cd799439013",
  "bookIds": [
    "507f1f77bcf86cd799439012",
    "507f1f77bcf86cd799439016",
    "507f1f77bcf86cd799439017"
  ],
  "loanDuration": 14,
  "notes": "Wypożyczenie na wakacje",
  "status": "completed",
  "result": {
    "successful": [
      "507f1f77bcf86cd799439012",
      "507f1f77bcf86cd799439016"
    ],
    "failed": [
      {
        "bookId": "507f1f77bcf86cd799439017",
        "reason": "Book not available"
      }
    ],
    "createdLoans": [
      "loan_507f1f77bcf86cd799439019",
      "loan_507f1f77bcf86cd799439020"
    ]
  },
  "idempotencyKey": "user13-bulk-loan-20250610-001",
  "processedAt": "2025-06-10T16:00:00.000Z",
  "createdAt": "2025-06-10T16:00:00.000Z",
  "_links": {
    "self": "/api/v1/orders/507f1f77bcf86cd799439018",
    "user": "/api/v1/users/507f1f77bcf86cd799439013",
    "loans": [
      "/api/v1/loans/507f1f77bcf86cd799439019",
      "/api/v1/loans/507f1f77bcf86cd799439020"
    ]
  }
}
```

### 3.7 Kolekcje ze Stronicowaniem

#### Przykład: GET /books

#### Parametry zapytania:
```
GET /api/v1/books?page=2&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true
```

#### Odpowiedź:
```json
{
  "data": [
    {
      "id": "book_507f1f77bcf86cd799439012",
      "title": "Władca Pierścieni: Drużyna Pierścienia",
      "authors": [{"id": "507f1f77bcf86cd799439011", "fullName": "J.R.R. Tolkien"}],
      "availableCopies": 7,
      "totalCopies": 10,
      "averageRating": 4.8
    }
  ],
  "pagination": {
    "page": 2,
    "limit": 10,
    "total": 156,
    "totalPages": 16,
    "hasNext": true,
    "hasPrev": true,
    "nextPage": 3,
    "prevPage": 1
  },
  "filters": {
    "author": "Tolkien",
    "genre": "fantasy",
    "available": true
  },
  "sorting": {
    "field": "title",
    "order": "asc"
  },
  "_links": {
    "self": "/api/v1/books?page=2&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true",
    "first": "/api/v1/books?page=1&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true",
    "prev": "/api/v1/books?page=1&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true",
    "next": "/api/v1/books?page=3&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true",
    "last": "/api/v1/books?page=16&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true"
  }
}
```

### 3.8 Batch Operations

#### Masowe Wypożyczenie (POST /batch-operations/bulk-loan):
```json
{
  "operations": [
    {
      "userId": "507f1f77bcf86cd799439013",
      "bookId": "507f1f77bcf86cd799439012",
      "loanDuration": 14
    },
    {
      "userId": "507f1f77bcf86cd799439013",
      "bookId": "507f1f77bcf86cd799439016",
      "loanDuration": 14
    }
  ],
  "executionMode": "atomic"
}
```

#### Odpowiedź:
```json
{
  "batchId": "batch_507f1f77bcf86cd799439021",
  "status": "completed",
  "executionMode": "atomic",
  "totalOperations": 2,
  "successfulOperations": 2,
  "failedOperations": 0,
  "results": [
    {
      "operation": 1,
      "status": "success",
      "loanId": "loan_507f1f77bcf86cd799439022",
      "bookId": "507f1f77bcf86cd799439012"
    },
    {
      "operation": 2,
      "status": "success",
      "loanId": "loan_507f1f77bcf86cd799439023",
      "bookId": "507f1f77bcf86cd799439016"
    }
  ],
  "executedAt": "2025-06-10T16:15:00.000Z",
  "duration": "0.325s"
}
```

### 3.9 Formaty Błędów

#### Błąd Walidacji (422):
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Validation failed",
    "details": [
      {
        "field": "email",
        "message": "Invalid email format"
      },
      {
        "field": "firstName",
        "message": "First name is required"
      }
    ]
  },
  "timestamp": "2025-06-10T16:20:00.000Z",
  "path": "/api/v1/books/507f1f77bcf86cd799439012",
  "method": "PUT"
}
```

#### Błąd Konfliktu Biznesowego (409):
```json
{
  "error": {
    "code": "BUSINESS_CONFLICT",
    "message": "Cannot delete author with existing books",
    "details": {
      "authorId": "507f1f77bcf86cd799439011",
      "booksCount": 15,
      "suggestion": "Remove author from all books before deletion"
    }
  },
  "timestamp": "2025-06-10T16:20:00.000Z",
  "path": "/api/v1/authors/507f1f77bcf86cd799439011",
  "method": "DELETE"
}
```

#### Błąd Not Found (404):
```json
{
  "error": {
    "code": "RESOURCE_NOT_FOUND",
    "message": "Book with id '507f1f77bcf86cd799439999' not found"
  },
  "timestamp": "2025-06-10T16:20:00.000Z",
  "path": "/api/v1/books/507f1f77bcf86cd799439999",
  "method": "GET"
}
```

## 4. Nagłówki HTTP

### 4.1 Nagłówki Żądań

| Nagłówek | Zastosowanie | Przykład | Opis |
|----------|--------------|----------|------|
| `Content-Type` | POST, PUT, PATCH | `application/json` | Format danych w body |
| `Accept` | Wszystkie | `application/json` | Preferowany format odpowiedzi |
| `If-Match` | PUT, PATCH, DELETE | `"507f1f77bcf86cd799439012-1736515800000"` | ETag dla walidacji konkurencji |
| `If-None-Match` | GET | `"507f1f77bcf86cd799439012-1736515800000"` | Walidacja cache |
| `Idempotency-Key` | POST (orders) | `user13-order-20250610-001` | Klucz idempotencji |
| `Authorization` | Wszystkie chronione | `Bearer eyJhbGciOiJIUzI1NiIs...` | Token autoryzacji |
| `X-Request-ID` | Wszystkie | `req_507f1f77bcf86cd799439030` | Identyfikator żądania |

### 4.2 Nagłówki Odpowiedzi

| Nagłówek | Zastosowanie | Przykład | Opis |
|----------|--------------|----------|------|
| `Content-Type` | Wszystkie z body | `application/json; charset=utf-8` | Format danych odpowiedzi |
| `ETag` | GET, PUT, PATCH | `"507f1f77bcf86cd799439012-1736515800000"` | Tag dla walidacji konkurencji |
| `Last-Modified` | GET | `Wed, 10 Jun 2025 15:30:00 GMT` | Data ostatniej modyfikacji |
| `Location` | 201, 202 | `/api/v1/books/507f1f77bcf86cd799439012` | URL utworzonego zasobu |
| `X-Total-Count` | Kolekcje | `156` | Łączna liczba elementów |
| `X-Page-Count` | Kolekcje | `16` | Liczba stron |
| `X-Rate-Limit-Remaining` | Wszystkie | `97` | Pozostałe żądania |
| `X-Request-ID` | Wszystkie | `req_507f1f77bcf86cd799439030` | Identyfikator żądania |
| `Cache-Control` | GET | `max-age=3600, must-revalidate` | Polityka cache |

## 5. Walidacja i Ograniczenia

### 5.1 Walidacja Danych Wejściowych

| Pole | Typ | Ograniczenia | Walidacja |
|------|-----|--------------|-----------|
| `firstName` | string | 1-50 znaków | Tylko litery, spacje, łączniki |
| `lastName` | string | 1-50 znaków | Tylko litery, spacje, łączniki |
| `email` | string | 5-100 znaków | Format email RFC 5322 |
| `isbn` | string | 10 lub 13 znaków | Format ISBN-10/13 z checksumą |
| `publishYear` | integer | 1000-2025 | Rok publikacji |
| `rating` | integer | 1-5 | Ocena recenzji |
| `totalCopies` | integer | 1-1000 | Liczba egzemplarzy |
| `loanDuration` | integer | 1-90 dni | Czas wypożyczenia |
| `phone` | string | 9-15 znaków | Format międzynarodowy |

### 5.2 Ograniczenia Biznesowe

| Zasada | Opis | Implementacja |
|--------|------|---------------|
| Maksymalne wypożyczenia | Użytkownik może mieć max 5 aktywnych wypożyczeń | Walidacja przy POST /loans |
| Unikalne ISBN | Każda książka ma unikalny ISBN | Indeks unique w bazie |
| Jeden autor - jedna recenzja | Użytkownik może dodać tylko jedną recenzję na książkę | Composite unique key |
| Dostępność książek | availableCopies ≤ totalCopies | Walidacja przy aktualizacji |
| Aktywne wypożyczenia | Nie można usunąć książki z aktywnymi wypożyczeniami | Check przed DELETE |

## 6. Statusy i Stany Zasobów

### 6.1 Stany Książki
- `available` - dostępna do wypożyczenia
- `unavailable` - wszystkie egzemplarze wypożyczone
- `maintenance` - w trakcie konserwacji
- `discontinued` - wycofana z obiegu

### 6.2 Stany Wypożyczenia
- `active` - aktywne wypożyczenie
- `overdue` - przeterminowane
- `returned` - zwrócone
- `cancelled` - anulowane
- `lost` - zgubione

### 6.3 Stany Zlecenia
- `pending` - oczekuje na przetworzenie
- `processing` - w trakcie przetwarzania
- `completed` - zakończone pomyślnie
- `failed` - zakończone niepowodzeniem
- `cancelled` - anulowane

### 6.4 Stany Użytkownika
- `active` - aktywny
- `inactive` - nieaktywny
- `suspended` - zawieszony
- `banned` - zbanowany

## 7. Przykłady Kompletnych Scenariuszy

### 7.1 Scenariusz: Wypożyczenie Książki z Walidacją ETag

#### Krok 1: Sprawdzenie dostępności
```http
GET /api/v1/books/507f1f77bcf86cd799439012
Accept: application/json
```

#### Odpowiedź:
```http
HTTP/1.1 200 OK
Content-Type: application/json
ETag: "507f1f77bcf86cd799439012-1736515800000"
{
  "id": "507f1f77bcf86cd799439012",
  "title": "Władca Pierścieni: Drużyna Pierścienia",
  "availableCopies": 3,
  "totalCopies": 10
}
```

#### Krok 2: Aktualizacja dostępności (symulacja konkurencji)
```http
PUT /api/v1/books/507f1f77bcf86cd799439012
Content-Type: application/json
If-Match: "507f1f77bcf86cd799439012-1736515800000"
{
  "availableCopies": 2
}
```

#### Odpowiedź (sukces):
```http
HTTP/1.1 200 OK
Content-Type: application/json
ETag: "507f1f77bcf86cd799439012-1736515860000"
{
  "id": "507f1f77bcf86cd799439012",
  "availableCopies": 2,
  "updatedAt": "2025-06-10T15:31:00.000Z"
}
```

#### Krok 3: Próba aktualizacji z nieaktualnym ETag
```http
PUT /api/v1/books/507f1f77bcf86cd799439012
Content-Type: application/json
If-Match: "507f1f77bcf86cd799439012-1736515800000"
{
  "availableCopies": 1
}
```

#### Odpowiedź (błąd konkurencji):
```http
HTTP/1.1 412 Precondition Failed
Content-Type: application/json
{
  "error": {
    "code": "PRECONDITION_FAILED",
    "message": "Resource has been modified by another request",
    "details": {
      "currentEtag": "507f1f77bcf86cd799439012-1736515860000",
      "providedEtag": "507f1f77bcf86cd799439012-1736515800000"
    }
  }
}
```

### 7.2 Scenariusz: POST Once Exactly dla Zlecenia

#### Krok 1: Pierwsze zlecenie
```http
POST /api/v1/orders
Content-Type: application/json
Idempotency-Key: user13-bulk-loan-20250610-001
{
  "type": "bulk_loan",
  "userId": "507f1f77bcf86cd799439013",
  "bookIds": ["507f1f77bcf86cd799439012", "507f1f77bcf86cd799439016"]
}
```

#### Odpowiedź:
```http
HTTP/1.1 201 Created
Content-Type: application/json
Location: /api/v1/orders/507f1f77bcf86cd799439018
{
  "id": "order_507f1f77bcf86cd799439018",
  "status": "completed",
  "result": {
    "successful": ["507f1f77bcf86cd799439012", "507f1f77bcf86cd799439016"],
    "failed": [],
    "createdLoans": ["loan_507f1f77bcf86cd799439019", "loan_507f1f77bcf86cd799439020"]
  }
}
```

#### Krok 2: Powtórzenie tego samego zlecenia
```http
POST /api/v1/orders
Content-Type: application/json
Idempotency-Key: user13-bulk-loan-20250610-001
{
  "type": "bulk_loan",
  "userId": "507f1f77bcf86cd799439013",
  "bookIds": ["507f1f77bcf86cd799439012", "507f1f77bcf86cd799439016"]
}
```

#### Odpowiedź (identyczna jak poprzednio):
```http
HTTP/1.1 201 Created
Content-Type: application/json
Location: /api/v1/orders/507f1f77bcf86cd799439018
{
  "id": "order_507f1f77bcf86cd799439018",
  "status": "completed",
  "result": {
    "successful": ["507f1f77bcf86cd799439012", "507f1f77bcf86cd799439016"],
    "failed": [],
    "createdLoans": ["loan_507f1f77bcf86cd799439019", "loan_507f1f77bcf86cd799439020"]
  }
}
```

### 7.3 Scenariusz: Atomowa Operacja Batch

#### Żądanie:
```http
POST /api/v1/batch-operations/bulk-return
Content-Type: application/json
{
  "operations": [
    {
      "loanId": "loan_507f1f77bcf86cd799439019",
      "returnDate": "2025-06-10T16:30:00.000Z"
    },
    {
      "loanId": "loan_507f1f77bcf86cd799439020",
      "returnDate": "2025-06-10T16:30:00.000Z"
    }
  ],
  "executionMode": "atomic"
}
```

#### Odpowiedź (sukces):
```http
HTTP/1.1 200 OK
Content-Type: application/json
{
  "batchId": "batch_507f1f77bcf86cd799439025",
  "status": "completed",
  "totalOperations": 2,
  "successfulOperations": 2,
  "failedOperations": 0,
  "results": [
    {
      "operation": 1,
      "status": "success",
      "loanId": "loan_507f1f77bcf86cd799439019",
      "bookId": "507f1f77bcf86cd799439012",
      "updatedAvailableCopies": 3
    },
    {
      "operation": 2,
      "status": "success",
      "loanId": "loan_507f1f77bcf86cd799439020",
      "bookId": "507f1f77bcf86cd799439016",
      "updatedAvailableCopies": 5
    }
  ],
  "executedAt": "2025-06-10T16:30:00.000Z",
  "duration": "0.150s"
}
```

## 8. Mapowanie Wymagań na Implementację

| Wymaganie | Zasób | Implementacja |
|-----------|-------|---------------|
| **Proste zasoby CRUD** | `/authors/{id}` | Pełny CRUD z walidacją i ETag |
| **Zasoby-kolekcje ze stronicowaniem** | `/books` | Parametry page, limit, sort z metadanymi |
| **Warunková aktualizacja (Lost Update)** | `/books/{id}`, `/loans/{id}` | If-Match header z ETag validation |
| **POST once exactly** | `/orders` | Idempotency-Key header z TTL storage |
| **Zasoby-kontrolery** | `/batch-operations/*` | Atomowe operacje na wielu zasobach |

## 9. Podsumowanie Specyfikacji

### 9.1 Statystyki API
- **Liczba zasobów:** 8 głównych typów
- **Liczba endpointów:** 24 unikalne ścieżki
- **Obsługiwane metody HTTP:** GET, POST, PUT, PATCH, DELETE, HEAD
- **Formaty danych:** JSON (wejście i wyjście)
- **Mechanizmy bezpieczeństwa:** ETag, Idempotency-Key, Authorization

### 9.2 Zgodność z REST
- ✅ **Uniform Interface:** Konsystentne użycie metod HTTP
- ✅ **Stateless:** Każde żądanie zawiera pełny kontekst
- ✅ **Cacheable:** Nagłówki Cache-Control i ETag
- ✅ **Client-Server:** Wyraźny podział odpowiedzialności
- ✅ **Layered System:** Możliwość dodania proxy, cache, load balancer
- ✅ **HATEOAS:** Linki _links w odpowiedziach

Ta specyfikacja stanowi kompletną dokumentację tabelaryczną dla systemu REST zarządzania biblioteką, spełniającą wszystkie wymagania projektowe.": "2025-06-10T16:20:00.000Z",
  "path": "/api/v1/users",
  "method": "POST"
}
```

#### Błąd Konkurencji (412):
```json
{
  "error": {
    "code": "PRECONDITION_FAILED",
    "message": "Resource has been modified by another request",
    "details": {
      "currentEtag": "\"507f1f77bcf86cd799439012-1736515900000\"",
      "providedEtag": "\"507f1f77bcf86cd799439012-1736515800000\""
    }
  },
  "timestamp