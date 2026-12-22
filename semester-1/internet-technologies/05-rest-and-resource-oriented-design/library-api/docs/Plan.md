# The simplest possible REST API plan: a library system

## 1. Concept
**A library management system**, held in memory, without a database.

## 2. Technology
- **Backend**: Python + Flask (a single file)
- **Data**: Python dictionaries in memory
- **Server**: the Flask development server

## 3. Resource hierarchy

```
/api/v1/
├── /authors                    # Author collection (CRUD)
├── /authors/{id}              # One author (CRUD)
├── /books                     # Book collection (paging)
├── /books/{id}                # One book (lost update: ETag)
├── /orders                    # Orders (POST exactly once)
└── /bulk-update               # Controller (updates several books)
```

## 4. In-memory data structures

```python
# Global dictionaries
authors = {}
books = {}
orders = {}
idempotency_keys = {}  # TTL: until the application restarts
etags = {}             # Versioning
```

## 5. Implementing the requirements

### 5.1 CRUD: authors (in memory)
```python
authors = {
    "1": {"id": "1", "name": "Tolkien", "etag": "v1"},
    "2": {"id": "2", "name": "Sapkowski", "etag": "v1"}
}
```

### 5.2 A paged collection: books
```python
# Paging with a slice
def paginate(data, page, limit):
    start = (page - 1) * limit
    end = start + limit
    return list(data.values())[start:end]
```

### 5.3 The lost update problem: ETag
```python
# ETag generator
import hashlib
def generate_etag(data):
    return hashlib.md5(str(data).encode()).hexdigest()[:8]
```

### 5.4 POST exactly once: Idempotency-Key
```python
idempotency_keys = {}  # {key: response}
```

### 5.5 Controller: bulk update
```python
def bulk_update(book_ids, updates):
    # Atomic update in memory
    for book_id in book_ids:
        if book_id in books:
            books[book_id].update(updates)
```

## 6. Sample implementation (app.py)

```python
from flask import Flask, request, jsonify
import hashlib
import uuid

app = Flask(__name__)

# In-memory data
authors = {}
books = {}
orders = {}
idempotency_keys = {}

def generate_etag(data):
    return hashlib.md5(str(data).encode()).hexdigest()[:8]

# CRUD: authors
@app.route('/authors', methods=['GET', 'POST'])
def authors_collection():
    if request.method == 'GET':
        return jsonify(list(authors.values()))
    else:  # POST
        data = request.json
        author_id = str(uuid.uuid4())
        author = {**data, "id": author_id, "etag": generate_etag(data)}
        authors[author_id] = author
        return jsonify(author), 201

@app.route('/authors/<id>', methods=['GET', 'PUT', 'DELETE'])
def author_resource(id):
    if id not in authors:
        return '', 404
    
    if request.method == 'GET':
        return jsonify(authors[id])
    elif request.method == 'PUT':
        data = request.json
        authors[id] = {**data, "id": id, "etag": generate_etag(data)}
        return jsonify(authors[id])
    else:  # DELETE
        del authors[id]
        return '', 204

# Paging: books
@app.route('/books', methods=['GET'])
def books_collection():
    page = int(request.args.get('page', 1))
    limit = int(request.args.get('limit', 10))
    
    all_books = list(books.values())
    start = (page - 1) * limit
    end = start + limit
    
    return jsonify({
        "data": all_books[start:end],
        "page": page,
        "limit": limit,
        "total": len(all_books)
    })

# Lost update: ETag
@app.route('/books/<id>', methods=['PUT'])
def book_update(id):
    if id not in books:
        return '', 404
    
    if_match = request.headers.get('If-Match')
    if if_match != books[id]['etag']:
        return '', 412  # Precondition Failed
    
    data = request.json
    books[id] = {**data, "id": id, "etag": generate_etag(data)}
    return jsonify(books[id])

# POST exactly once: idempotency
@app.route('/orders', methods=['POST'])
def create_order():
    idempotency_key = request.headers.get('Idempotency-Key')
    
    if idempotency_key in idempotency_keys:
        return idempotency_keys[idempotency_key]
    
    data = request.json
    order_id = str(uuid.uuid4())
    order = {**data, "id": order_id}
    orders[order_id] = order
    
    response = jsonify(order), 201
    if idempotency_key:
        idempotency_keys[idempotency_key] = response
    
    return response

# Controller: bulk update
@app.route('/bulk-update', methods=['POST'])
def bulk_update():
    data = request.json
    book_ids = data.get('bookIds', [])
    updates = data.get('updates', {})
    
    updated = []
    for book_id in book_ids:
        if book_id in books:
            books[book_id].update(updates)
            books[book_id]['etag'] = generate_etag(books[book_id])
            updated.append(books[book_id])
    
    return jsonify({"updated": updated})

if __name__ == '__main__':
    # Sample data
    books["1"] = {"id": "1", "title": "Hobbit", "copies": 5, "etag": "v1"}
    books["2"] = {"id": "2", "title": "LOTR", "copies": 3, "etag": "v1"}
    
    app.run(debug=True)
```

## 7. Service documentation

| URI | GET | POST | PUT | PATCH | DELETE |
|-----|-----|------|-----|-------|--------|
| /authors | list authors | add an author | X | X | X |
| /authors/{id} | the author | X | update | partial update | delete |
| /books | list books / paging | add a book | X | X | X |
| /books/{id} | the book | X | update (ETag) | partial update (ETag) | delete |
| /orders | list orders | create an order (idempotent) | X | X | X |
| /batch/bulk-update | X | update several books | X | X | X |

## 8. Running it

```bash
pip install flask
python app.py
# The server is at http://localhost:5000
```

## 9. Testing in Postman

```bash
# CRUD: an author
POST /authors {"name": "Tolkien"}
GET /authors/1
PUT /authors/1 {"name": "J.R.R. Tolkien"}
DELETE /authors/1

# Paging
GET /books?page=1&limit=2

# Lost update
GET /books/1  # Get the ETag
PUT /books/1 + Header: If-Match: "v1"

# Idempotency
POST /orders + Header: Idempotency-Key: "key123"

# Bulk update
POST /bulk-update {"bookIds": ["1","2"], "updates": {"copies": 10}}
```
