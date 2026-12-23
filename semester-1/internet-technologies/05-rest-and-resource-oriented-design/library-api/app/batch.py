from datetime import datetime
from copy import deepcopy  # For the state snapshot
from flask import Blueprint, request, jsonify

# Relative imports from the 'app' package
from .data import authors, books
from .utils import (
    create_error_response,
    generate_etag,
    idempotent,
    validate_batch_update_data
)

# The blueprint for bulk operations
batch_bp = Blueprint('batch_api', __name__, url_prefix='/api/v1/batch')


# route() registers the function it is given, so @idempotent must be applied
# first (below it); above it, the undecorated function was registered.
@batch_bp.route('/bulk-update', methods=['POST'])
@idempotent
def bulk_update():
    """
    Updates several books in one atomic operation.
    Expects JSON: {"bookIds": ["1", "2"], "updates": {"copies": 10}, "requestId": "unique-id"}  # requestId for idempotency
    """
    data = request.json
    book_ids = data.get('bookIds')
    updates = data.get('updates')

    # Validate the whole request
    is_valid, error_msg = validate_batch_update_data(data)
    if not is_valid:
        return create_error_response("Validation error", 412, error_msg)

    # Check that every book exists (pre-validation)
    missing_books = [bid for bid in book_ids if bid not in books]
    if missing_books:
        return create_error_response(
            "Precondition failed: Missing books",
            412,
            f"Books not found: {missing_books}"
        )

    # Phase 1: snapshot the state before the transaction (for rollback)
    books_snapshot = deepcopy(books)  # Deep copy, for atomicity

    try:
        # Phase 2: apply the update
        updated_books = []
        for book_id in book_ids:
            book = books[book_id]
            book.update(updates)  # Update the fields
            book['updated_at'] = datetime.now().isoformat()
            book['etag'] = generate_etag(book)
            updated_books.append({**book})  # A copy for the response; the original is not modified

        # Every update succeeded: the transaction is committed (already stored)

        response_data = {
            "status": "Completed successfully",
            "updated_count": len(updated_books),
            "updated_book_ids": book_ids,  # For traceability
            "updated_books": updated_books  # Full data (in a real API, remove sensitive fields)
        }
        return jsonify(response_data), 200

    except Exception as e:
        # Phase 3: roll back on error
        books.clear()
        books.update(books_snapshot)  # Restore the state
        return create_error_response(
            "Transaction failed",
            500,
            f"Error during bulk update: {str(e)}. State rolled back."
        )