"""POST /api/v1/batch/bulk-update is idempotent: it needs an Idempotency-Key, and
a repeated key returns the first response instead of updating again."""
import pytest

from app import create_app
from app.data import books
from app.sample_data import initialize_sample_data

URL = "/api/v1/batch/bulk-update"


@pytest.fixture
def client():
    initialize_sample_data()
    return create_app().test_client()


def first_book_id() -> str:
    return next(iter(books))


def test_a_key_is_required(client):
    response = client.post(URL, json={"bookIds": [first_book_id()], "updates": {"copies": 7}})
    assert response.status_code == 400


def test_a_repeated_key_does_not_update_again(client):
    book_id = first_book_id()
    body = {"bookIds": [book_id], "updates": {"copies": 7}}
    headers = {"Idempotency-Key": "bulk-1"}

    first = client.post(URL, json=body, headers=headers)
    assert first.status_code == 200
    stamp = books[book_id]["updated_at"]

    books[book_id]["copies"] = 1              # someone else changes the book meanwhile
    again = client.post(URL, json=body, headers=headers)
    assert again.status_code == 200
    assert again.get_json() == first.get_json()
    assert books[book_id]["copies"] == 1, "the repeated request was applied again"
    assert books[book_id]["updated_at"] == stamp
