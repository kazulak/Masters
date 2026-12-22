# NAGŁÓWEK
# Operacje HTTP na Zasobach

| URI | GET | POST | PUT | PATCH | DELETE |
|-----|-----|------|-----|-------|--------|
| `/authors` | lista autorów/stronicowanie | dodaj autora | X | X | X |
| `/authors/{id}` | info o autorze | X | aktualizacja | aktualizacja częściowa | usuń autora |
| `/books` | lista książek/stronicowanie | dodaj książkę | X | X | X |
| `/books/{id}` | info o książce | X | aktualizacja (ETag) | aktualizacja częściowa (ETag) | usuń książkę |
| `/books/{id}/reviews` | lista recenzji | dodaj recenzję | X | X | X |
| `/books/{id}/reviews/{rid}` | info o recenzji | X | aktualizacja recenzji | aktualizacja częściowa | usuń recenzję |
| `/users` | lista użytkowników | rejestracja użytkownika | X | X | X |
| `/users/{id}` | info o użytkowniku | X | aktualizacja | aktualizacja częściowa | zamknij konto |
| `/users/{id}/loans` | lista wypożyczeń | X | X | X | X |
| `/loans` | lista wypożyczeń | wypożycz książkę | X | X | X |
| `/loans/{id}` | info o wypożyczeniu | X | przedłużenie/zwrot (ETag) | przedłużenie/zwrot częściowe | anuluj wypożyczenie |
| `/orders` | lista zleceń | złóż zlecenie (Idempotency-Key) | X | X | X |
| `/orders/{id}` | info o zleceniu | X | X | X | anuluj zlecenie |
| `/batch-operations/bulk-loan` | X | masowe wypożyczenie | X | X | X |
| `/batch-operations/bulk-return` | X | masowy zwrot | X | X | X |
| `/batch-operations/inventory-update` | X | aktualizacja inwentarza | X | X | X |
# NAGŁÓWEK
# Plan Projektu REST - System Zarządzania Biblioteką

## 1. Koncepcja Aplikacji

**Temat:** System zarządzania biblioteką cyfrową
**Uzasadnienie:** Temat jest intuicyjny, pozwala na naturalną hierarchię zasobów i implementację wszystkich wymaganych funkcjonalności REST.

## 2. Wybór Technologii

### Backend Framework
Python + Flask/FastAPI

### Baza Danych
**Rekomendacja: MongoDB (z Mongoose ODM)**
- NoSQL dobrze współgra z JSON
- Elastyczne schematy
- Łatwe stronicowanie

## 3. Hierarchia Zasobów

```
/api/v1/
├── /books                    # Kolekcja książek
│   ├── /{bookId}            # Pojedyncza książka
│   ├── /{bookId}/reviews    # Kolekcja recenzji książki
│   └── /{bookId}/reviews/{reviewId}  # Pojedyncza recenzja
├── /authors                 # Kolekcja autorów
│   └── /{authorId}          # Pojedynczy autor
├── /users                   # Kolekcja użytkowników
│   ├── /{userId}            # Pojedynczy użytkownik
│   └── /{userId}/loans      # Wypożyczenia użytkownika
├── /loans                   # Kolekcja wypożyczeń
│   └── /{loanId}            # Pojedyncze wypożyczenie
├── /orders                  # Zlecenia (POST once exactly)
│   └── /{orderId}           # Pojedyncze zlecenie
└── /batch-operations        # Kontroler do operacji batch
    ├── /bulk-return         # Zwrot wielu książek
    └── /bulk-loan           # Wypożyczenie wielu książek
```

## 4. Implementacja Wymagań REST

### 4.1 Proste zasoby CRUD
**Zasób: `/authors/{authorId}`**
- GET - pobierz autora
- POST - utwórz autora (na kolekcji /authors)
- PUT - aktualizuj autora
- DELETE - usuń autora

### 4.2 Zasoby-kolekcje ze stronicowaniem
**Zasób: `/books`**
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

### 4.3 Aktualizacja warunkowa (Lost Update Problem)
**Zasób: `/books/{bookId}`**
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
- Zwraca 412 Precondition Failed jeśli ETag się nie zgadza
- Zwraca 200 + nowy ETag przy sukcesie

### 4.4 POST once exactly
**Zasób: `/orders`**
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
- Serwer zapamiętuje Idempotency-Key
- Powtórne żądanie z tym samym kluczem zwraca ten sam rezultat
- TTL na klucze: 24h

### 4.5 Zasoby-kontrolery
**Zasób: `/batch-operations/bulk-return`**
```
POST /batch-operations/bulk-return
Content-Type: application/json

{
  "loanIds": ["loan1", "loan2", "loan3"],
  "returnDate": "2025-06-10T10:00:00Z"
}
```
- Atomicznie aktualizuje wszystkie wypożyczenia
- Aktualizuje dostępność książek
- Zapisuje historię operacji

## 5. Formaty Danych

### 5.1 Książka
```json
{
  "id": "book123",
  "title": "Władca Pierścieni",
  "authors": ["author1", "author2"],
  "isbn": "978-83-7469-000-0",
  "publishYear": 1954,
  "genre": ["fantasy", "przygodowa"],
  "totalCopies": 10,
  "availableCopies": 7,
  "description": "Opis książki...",
  "createdAt": "2025-01-01T00:00:00Z",
  "updatedAt": "2025-06-10T10:00:00Z",
  "etag": "abc123def456"
}
```

### 5.2 Autor
```json
{
  "id": "author1",
  "firstName": "John",
  "lastName": "Tolkien",
  "dateOfBirth": "1892-01-03",
  "nationality": "British",
  "biography": "Opis autora...",
  "createdAt": "2025-01-01T00:00:00Z",
  "updatedAt": "2025-06-10T10:00:00Z",
  "etag": "xyz789abc123"
}
```

### 5.3 Użytkownik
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

### 5.4 Wypożyczenie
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

## 6. Kody Odpowiedzi HTTP

| Kod | Znaczenie | Kiedy używać |
|-----|-----------|--------------|
| 200 | OK | Sukces GET, PUT |
| 201 | Created | Sukces POST (tworzenie) |
| 204 | No Content | Sukces DELETE |
| 400 | Bad Request | Błędne dane wejściowe |
| 401 | Unauthorized | Brak autoryzacji |
| 403 | Forbidden | Brak uprawnień |
| 404 | Not Found | Zasób nie istnieje |
| 409 | Conflict | Konflikt biznesowy |
| 412 | Precondition Failed | Błędny ETag |
| 422 | Unprocessable Entity | Błędy walidacji |
| 429 | Too Many Requests | Rate limiting |
| 500 | Internal Server Error | Błąd serwera |

## 7. Struktura Projektu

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

## 8. Przykładowe Scenariusze Testowe

### 8.1 CRUD na autorze
1. POST /authors (utworzenie)
2. GET /authors/{id} (odczyt)
3. PUT /authors/{id} (aktualizacja)
4. DELETE /authors/{id} (usunięcie)

### 8.2 Stronicowanie książek
1. GET /books?page=1&limit=5
2. GET /books?page=2&limit=5
3. Weryfikacja linków next/prev

### 8.3 Lost Update Prevention
1. GET /books/{id} (pobranie ETag)
2. PUT z poprawnym ETag (sukces)
3. PUT z nieaktualnym ETag (412 error)

### 8.4 Idempotency
1. POST /orders z Idempotency-Key
2. Powtórny POST z tym samym kluczem
3. Weryfikacja identycznej odpowiedzi

### 8.5 Batch Operations
1. POST /batch-operations/bulk-loan
2. Weryfikacja atomowości operacji
3. Test rollback przy błędzie

## 9. Plan Implementacji

### Faza 1: Setup
- Konfiguracja Python + FastAPI
- Podłączenie MongoDB
- Podstawowa struktura projektu

### Faza 2: Modele i CRUD
- Modele danych (Mongoose)
- Podstawowe operacje CRUD
- Walidacja danych

### Faza 3: Funkcjonalności REST
- Stronicowanie
- ETag i warunkowe aktualizacje
- Idempotency
- Batch operations

### Faza 4: Testy i Dokumentacja
- Testowanie w Postman
- Dokumentacja API
- Prezentacja

## 10. Prezentacja Projektu

### Narzędzia demonstracji:
1. **Postman Collection** - przygotowane zapytania
2. **Curl scripts** - przykłady z linii poleceń
3. **Simple HTML client** - podstawowy interfejs (opcjonalnie)

### Scenariusz prezentacji:
1. Demonstracja CRUD na autorach
2. Stronicowanie kolekcji książek
3. Test Lost Update Problem
4. Pokazanie POST once exactly
5. Batch operation na wypożyczeniach

Ten plan zapewnia pełną implementację wszystkich wymagań projektu przy jednoczesnym zachowaniu edukacyjnego charakteru zadania.
# NAGŁÓWEK
# Projekt Usługi REST - System Zarządzania Biblioteką

## 1. Hierarchia Zasobów

### 1.1 Struktura Hierarchiczna

```
/api/v1/
├── /authors                              # Kolekcja autorów
│   └── /{authorId}                       # Pojedynczy autor
├── /books                                # Kolekcja książek
│   ├── /{bookId}                         # Pojedyncza książka
│   └── /{bookId}/reviews                 # Kolekcja recenzji książki
│       └── /{reviewId}                   # Pojedyncza recenzja
├── /users                                # Kolekcja użytkowników
│   ├── /{userId}                         # Pojedynczy użytkownik
│   └── /{userId}/loans                   # Kolekcja wypożyczeń użytkownika
├── /loans                                # Kolekcja wszystkich wypożyczeń
│   └── /{loanId}                         # Pojedyncze wypożyczenie
├── /orders                               # Kolekcja zleceń (POST once exactly)
│   └── /{orderId}                        # Pojedyncze zlecenie
└── /batch-operations                     # Kontrolery batch
    ├── /bulk-loan                        # Kontroler masowego wypożyczenia
    ├── /bulk-return                      # Kontroler masowego zwrotu
    └── /inventory-update                 # Kontroler aktualizacji inwentarza
```

### 1.2 Relacje między Zasobami

| Zasób Nadrzędny | Zasób Podrzędny | Typ Relacji | Opis |
|-----------------|-----------------|-------------|------|
| /books | /books/{id}/reviews | 1:N | Książka może mieć wiele recenzji |
| /users | /users/{id}/loans | 1:N | Użytkownik może mieć wiele wypożyczeń |
| /authors | /books | N:M | Autor może napisać wiele książek, książka może mieć wielu autorów |
| /users | /loans | 1:N | Użytkownik może mieć wiele wypożyczeń |
| /books | /loans | 1:N | Książka może być wypożyczona wiele razy |

## 2. Operacje HTTP na Zasobach

### 2.1 Kolekcja Autorów (/authors)

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /authors | Pobierz listę autorów | 200 | Zwraca stronicowaną listę autorów z możliwością filtrowania |
| POST | /authors | Utwórz nowego autora | 201, 400, 409, 422 | Tworzy nowego autora w systemie |
| HEAD | /authors | Metadane kolekcji | 200 | Zwraca nagłówki bez body (liczba autorów, ETag kolekcji) |

### 2.2 Pojedynczy Autor (/authors/{authorId})

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /authors/{id} | Pobierz dane autora | 200, 404 | Zwraca szczegóły konkretnego autora |
| PUT | /authors/{id} | Aktualizuj autora | 200, 400, 404, 412, 422 | Pełna aktualizacja danych autora z obsługą ETag |
| PATCH | /authors/{id} | Częściowa aktualizacja | 200, 400, 404, 412, 422 | Częściowa aktualizacja wybranych pól |
| DELETE | /authors/{id} | Usuń autora | 204, 404, 409 | Usuwa autora (jeśli nie ma powiązanych książek) |
| HEAD | /authors/{id} | Metadane autora | 200, 404 | Zwraca nagłówki z ETag do walidacji |

### 2.3 Kolekcja Książek (/books)

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /books | Pobierz listę książek | 200 | Stronicowana lista z filtrowaniem i sortowaniem |
| POST | /books | Utwórz nową książkę | 201, 400, 409, 422 | Dodaje nową książkę do katalogu |
| HEAD | /books | Metadane kolekcji | 200 | Informacje o liczbie książek i metadanych kolekcji |

### 2.4 Pojedyncza Książka (/books/{bookId})

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /books/{id} | Pobierz dane książki | 200, 404 | Szczegóły książki z dostępnością |
| PUT | /books/{id} | Aktualizuj książkę | 200, 400, 404, 412, 422 | Pełna aktualizacja z walidacją ETag (Lost Update Prevention) |
| PATCH | /books/{id} | Częściowa aktualizacja | 200, 400, 404, 412, 422 | Aktualizacja wybranych pól (np. dostępności) |
| DELETE | /books/{id} | Usuń książkę | 204, 404, 409 | Usuwa książkę (jeśli nie jest wypożyczona) |
| HEAD | /books/{id} | Metadane książki | 200, 404 | ETag dla walidacji współbieżności |

### 2.5 Kolekcja Recenzji (/books/{bookId}/reviews)

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /books/{id}/reviews | Pobierz recenzje książki | 200, 404 | Lista recenzji dla konkretnej książki |
| POST | /books/{id}/reviews | Dodaj recenzję | 201, 400, 404, 409, 422 | Nowa recenzja (jeden użytkownik - jedna recenzja) |

### 2.6 Pojedyncza Recenzja (/books/{bookId}/reviews/{reviewId})

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /books/{bookId}/reviews/{reviewId} | Pobierz recenzję | 200, 404 | Szczegóły konkretnej recenzji |
| PUT | /books/{bookId}/reviews/{reviewId} | Aktualizuj recenzję | 200, 400, 403, 404, 412 | Autor może aktualizować swoją recenzję |
| DELETE | /books/{bookId}/reviews/{reviewId} | Usuń recenzję | 204, 403, 404 | Autor może usunąć swoją recenzję |

### 2.7 Kolekcja Użytkowników (/users)

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /users | Pobierz listę użytkowników | 200 | Stronicowana lista użytkowników (admin) |
| POST | /users | Zarejestruj użytkownika | 201, 400, 409, 422 | Rejestracja nowego użytkownika |

### 2.8 Pojedynczy Użytkownik (/users/{userId})

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /users/{id} | Pobierz dane użytkownika | 200, 403, 404 | Profil użytkownika (własny lub admin) |
| PUT | /users/{id} | Aktualizuj użytkownika | 200, 400, 403, 404, 412 | Aktualizacja profilu z ETag |
| PATCH | /users/{id} | Częściowa aktualizacja | 200, 400, 403, 404, 412 | Zmiana wybranych danych profilu |
| DELETE | /users/{id} | Usuń konto | 204, 403, 404, 409 | Deaktywacja konta (jeśli brak aktywnych wypożyczeń) |

### 2.9 Wypożyczenia Użytkownika (/users/{userId}/loans)

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /users/{id}/loans | Pobierz wypożyczenia użytkownika | 200, 403, 404 | Historia wypożyczeń konkretnego użytkownika |

### 2.10 Kolekcja Wypożyczeń (/loans)

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /loans | Pobierz wszystkie wypożyczenia | 200 | Stronicowana lista wypożyczeń (admin) |
| POST | /loans | Utwórz wypożyczenie | 201, 400, 409, 422 | Nowe wypożyczenie książki |

### 2.11 Pojedyncze Wypożyczenie (/loans/{loanId})

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /loans/{id} | Pobierz dane wypożyczenia | 200, 403, 404 | Szczegóły wypożyczenia |
| PUT | /loans/{id} | Aktualizuj wypożyczenie | 200, 400, 403, 404, 412 | Przedłużenie lub zwrot z ETag |
| PATCH | /loans/{id} | Częściowa aktualizacja | 200, 400, 403, 404, 412 | Zmiana statusu lub daty zwrotu |
| DELETE | /loans/{id} | Anuluj wypożyczenie | 204, 403, 404, 409 | Anulowanie (tylko jeśli nie rozpoczęte) |

### 2.12 Kolekcja Zleceń (/orders) - POST Once Exactly

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /orders | Pobierz zlecenia | 200 | Lista zleceń z możliwością filtrowania |
| POST | /orders | Utwórz zlecenie | 201, 400, 409, 422 | Nowe zlecenie z Idempotency-Key |

### 2.13 Pojedyncze Zlecenie (/orders/{orderId})

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| GET | /orders/{id} | Pobierz status zlecenia | 200, 404 | Status przetwarzania zlecenia |
| DELETE | /orders/{id} | Anuluj zlecenie | 204, 404, 409 | Anulowanie (tylko jeśli w trakcie) |

### 2.14 Kontrolery Batch Operations

| Metoda HTTP | Endpoint | Znaczenie | Kod Odpowiedzi | Opis |
|-------------|----------|-----------|----------------|------|
| POST | /batch-operations/bulk-loan | Masowe wypożyczenie | 200, 400, 422 | Atomowe wypożyczenie wielu książek |
| POST | /batch-operations/bulk-return | Masowy zwrot | 200, 400, 422 | Atomowy zwrot wielu książek |
| POST | /batch-operations/inventory-update | Aktualizacja inwentarza | 200, 400, 422 | Atomowa aktualizacja dostępności |

## 3. Data formats

### 3.1 Author

#### Input (POST/PUT):
```json
{
  "firstName": "John Ronald Reuel",
  "lastName": "Tolkien",
  "dateOfBirth": "1892-01-03",
  "dateOfDeath": "1973-09-02",
  "nationality": "British",
  "biography": "British philologist, linguist and writer...",
  "website": "https://www.tolkiensociety.org"
}
```

#### Output (GET):
```json
{
  "id": "author_507f1f77bcf86cd799439011",
  "firstName": "John Ronald Reuel",
  "lastName": "Tolkien",
  "fullName": "John Ronald Reuel Tolkien",
  "dateOfBirth": "1892-01-03",
  "dateOfDeath": "1973-09-02",
  "nationality": "British",
  "biography": "British philologist, linguist and writer...",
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

#### Partial update (PATCH):
```json
{
  "biography": "Updated author biography...",
  "website": "https://new-website.com"
}
```

### 3.2 Book

#### Input (POST/PUT):
```json
{
  "title": "The Lord of the Rings: The Fellowship of the Ring",
  "originalTitle": "The Lord of the Rings: The Fellowship of the Ring",
  "authors": ["507f1f77bcf86cd799439011"],
  "isbn": "978-83-7469-123-4",
  "publishYear": 1954,
  "publisher": "Wydawnictwo Amber",
  "pages": 635,
  "language": "pl",
  "genres": ["fantasy", "adventure", "classic"],
  "description": "The first part of The Lord of the Rings trilogy...",
  "totalCopies": 10,
  "availableCopies": 7,
  "price": 45.99,
  "coverImage": "https://example.com/covers/lotr1.jpg"
}
```

#### Output (GET):
```json
{
  "id": "book_507f1f77bcf86cd799439012",
  "title": "The Lord of the Rings: The Fellowship of the Ring",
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
  "description": "The first part of The Lord of the Rings trilogy...",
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

### 3.3 User

#### Input (POST):
```json
{
  "email": "jan.kowalski@example.com",
  "password": "SecurePassword123!",
  "firstName": "Jan",
  "lastName": "Kowalski",
  "dateOfBirth": "1990-05-15",
  "phone": "+48123456789",
  "address": {
    "street": "123 Example Street",
    "city": "Warsaw",
    "postalCode": "00-001",
    "country": "Poland"
  }
}
```

#### Output (GET):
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
    "street": "123 Example Street",
    "city": "Warsaw",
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

### 3.4 Loan

#### Input (POST):
```json
{
  "userId": "507f1f77bcf86cd799439013",
  "bookId": "507f1f77bcf86cd799439012",
  "loanDuration": 14
}
```

#### Output (GET):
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
    "title": "The Lord of the Rings: The Fellowship of the Ring",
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

### 3.5 Review

#### Input (POST):
```json
{
  "userId": "507f1f77bcf86cd799439013",
  "rating": 5,
  "title": "A wonderful book!",
  "content": "One of the best fantasy books I have read...",
  "isRecommended": true
}
```

#### Output (GET):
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
  "title": "A wonderful book!",
  "content": "One of the best fantasy books I have read...",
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

### 3.6 Order - POST exactly once

#### Input (POST):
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
  "notes": "A loan for the holidays"
}
```

#### Output (GET):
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
  "notes": "A loan for the holidays",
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

### 3.7 Paged collections

#### Example: GET /books

#### Query parameters:
```
GET /api/v1/books?page=2&limit=10&sort=title&order=asc&author=Tolkien&genre=fantasy&available=true
```

#### Response:
```json
{
  "data": [
    {
      "id": "book_507f1f77bcf86cd799439012",
      "title": "The Lord of the Rings: The Fellowship of the Ring",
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

### 3.8 Batch operations

#### Bulk loan (POST /batch-operations/bulk-loan):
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

#### Response:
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

### 3.9 Error formats

#### Validation error (422):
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

#### Business conflict error (409):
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

#### Not found error (404):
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

## 4. HTTP headers

### 4.1 Request headers

| Header | Used with | Example | Description |
|----------|--------------|----------|------|
| `Content-Type` | POST, PUT, PATCH | `application/json` | Body format |
| `Accept` | All | `application/json` | Preferred response format |
| `If-Match` | PUT, PATCH, DELETE | `"507f1f77bcf86cd799439012-1736515800000"` | ETag for concurrency checks |
| `If-None-Match` | GET | `"507f1f77bcf86cd799439012-1736515800000"` | Cache validation |
| `Idempotency-Key` | POST (orders) | `user13-order-20250610-001` | Idempotency key |
| `Authorization` | All protected | `Bearer eyJhbGciOiJIUzI1NiIs...` | Authorization token |
| `X-Request-ID` | All | `req_507f1f77bcf86cd799439030` | Request id |

### 4.2 Response headers

| Header | Used with | Example | Description |
|----------|--------------|----------|------|
| `Content-Type` | All with a body | `application/json; charset=utf-8` | Response format |
| `ETag` | GET, PUT, PATCH | `"507f1f77bcf86cd799439012-1736515800000"` | Tag for concurrency checks |
| `Last-Modified` | GET | `Wed, 10 Jun 2025 15:30:00 GMT` | Last modification date |
| `Location` | 201, 202 | `/api/v1/books/507f1f77bcf86cd799439012` | URL of the created resource |
| `X-Total-Count` | Collections | `156` | Total number of items |
| `X-Page-Count` | Collections | `16` | Number of pages |
| `X-Rate-Limit-Remaining` | All | `97` | Remaining requests |
| `X-Request-ID` | All | `req_507f1f77bcf86cd799439030` | Request id |
| `Cache-Control` | GET | `max-age=3600, must-revalidate` | Cache policy |

## 5. Validation and constraints

### 5.1 Input validation

| Field | Type | Constraints | Validation |
|------|-----|--------------|-----------|
| `firstName` | string | 1-50 characters | Letters, spaces and hyphens only |
| `lastName` | string | 1-50 characters | Letters, spaces and hyphens only |
| `email` | string | 5-100 characters | RFC 5322 email format |
| `isbn` | string | 10 or 13 characters | ISBN-10/13 format with checksum |
| `publishYear` | integer | 1000-2025 | Publication year |
| `rating` | integer | 1-5 | Review rating |
| `totalCopies` | integer | 1-1000 | Number of copies |
| `loanDuration` | integer | 1-90 days | Loan duration |
| `phone` | string | 9-15 characters | International format |

### 5.2 Business constraints

| Rule | Description | Implementation |
|--------|------|---------------|
| Maximum loans | A user can have at most 5 active loans | Checked on POST /loans |
| Unique ISBN | Every book has a unique ISBN | A unique index in the database |
| One reviewer, one review | A user can add only one review per book | Composite unique key |
| Book availability | availableCopies ≤ totalCopies | Checked on update |
| Active loans | A book with active loans cannot be deleted | Checked before DELETE |

## 6. Resource statuses and states

### 6.1 Book states
- `available` - can be borrowed
- `unavailable` - every copy is on loan
- `maintenance` - being repaired
- `discontinued` - withdrawn

### 6.2 Loan states
- `active` - an active loan
- `overdue` - past its due date
- `returned` - returned
- `cancelled` - cancelled
- `lost` - lost

### 6.3 Order states
- `pending` - waiting to be processed
- `processing` - being processed
- `completed` - finished successfully
- `failed` - finished with a failure
- `cancelled` - cancelled

### 6.4 User states
- `active` - active
- `inactive` - inactive
- `suspended` - suspended
- `banned` - banned

## 7. Complete scenarios

### 7.1 Scenario: borrowing a book with ETag validation

#### Step 1: check availability
```http
GET /api/v1/books/507f1f77bcf86cd799439012
Accept: application/json
```

#### Response:
```http
HTTP/1.1 200 OK
Content-Type: application/json
ETag: "507f1f77bcf86cd799439012-1736515800000"
{
  "id": "507f1f77bcf86cd799439012",
  "title": "The Lord of the Rings: The Fellowship of the Ring",
  "availableCopies": 3,
  "totalCopies": 10
}
```

#### Step 2: update availability (simulating concurrency)
```http
PUT /api/v1/books/507f1f77bcf86cd799439012
Content-Type: application/json
If-Match: "507f1f77bcf86cd799439012-1736515800000"
{
  "availableCopies": 2
}
```

#### Response (success):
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

#### Step 3: try to update with a stale ETag
```http
PUT /api/v1/books/507f1f77bcf86cd799439012
Content-Type: application/json
If-Match: "507f1f77bcf86cd799439012-1736515800000"
{
  "availableCopies": 1
}
```

#### Response (concurrency error):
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

### 7.2 Scenario: POST exactly once for an order

#### Step 1: the first order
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

#### Response:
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

#### Step 2: the same order again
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

#### Response (identical to the first):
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

### 7.3 Scenario: an atomic batch operation

#### Request:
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

#### Response (success):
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

## 8. Requirements and their implementation

| Requirement | Resource | Implementation |
|-----------|-------|---------------|
| **Simple CRUD resources** | `/authors/{id}` | Full CRUD with validation and ETags |
| **Paged collection resources** | `/books` | page, limit and sort parameters, with metadata |
| **Conditional update (lost update)** | `/books/{id}`, `/loans/{id}` | If-Match header with ETag validation |
| **POST exactly once** | `/orders` | Idempotency-Key header, stored with a TTL |
| **Controller resources** | `/batch-operations/*` | Atomic operations on several resources |

## 9. Specification summary

### 9.1 API statistics
- **Resources:** 8 main types
- **Endpoints:** 24 unique paths
- **HTTP methods:** GET, POST, PUT, PATCH, DELETE, HEAD
- **Data formats:** JSON (input and output)
- **Safety mechanisms:** ETag, Idempotency-Key, Authorization

### 9.2 REST constraints
- ✅ **Uniform Interface:** consistent use of the HTTP methods
- ✅ **Stateless:** every request carries its full context
- ✅ **Cacheable:** Cache-Control and ETag headers
- ✅ **Client-Server:** a clear split of responsibilities
- ✅ **Layered System:** a proxy, cache or load balancer can be added
- ✅ **HATEOAS:** _links in the responses

This specification is the complete tabular documentation of the REST library management system and meets all the project requirements.": "2025-06-10T16:20:00.000Z",
  "path": "/api/v1/users",
  "method": "POST"
}
```

#### Concurrency error (412):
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