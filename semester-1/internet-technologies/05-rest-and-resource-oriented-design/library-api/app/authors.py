import uuid
from datetime import datetime
from copy import deepcopy  # For safe snapshots
from flask import Blueprint, request, jsonify, url_for

# Relative imports from the 'app' package
from .data import authors, books  # books, for the cascading delete
from .utils import (
    create_error_response,
    validate_author_data,
    paginate_data,
    generate_etag,
    etag_precondition_check,
    idempotent,
    idempotent_patch
)

# The blueprint: 'authors_api' is its name, __name__ helps Flask find resources, and
# url_prefix adds '/api/v1/authors' to every route in this file.
authors_bp = Blueprint('authors_api', __name__, url_prefix='/api/v1/authors')

# The author collection. The decorator is @authors_bp.route and the path is '',
# because the blueprint already defines the prefix.
@authors_bp.route('', methods=['GET', 'POST'])
def authors_collection():
    """
    GET /authors - lists all authors
    POST /authors - adds an author
    """
    
    if request.method == 'GET':
        # Paging parameters, as in the other endpoints
        try:
            page = int(request.args.get('page', 1))
            limit = int(request.args.get('limit', 10))
        except ValueError:
            return create_error_response("Invalid pagination parameters", 400,
                                       "Parameters 'page' and 'limit' must be positive integers")

        # Validate the parameters
        if page < 1:
            return create_error_response("Invalid page parameter", 400,
                                       "Parameter 'page' must be greater than 0")

        if limit < 1 or limit > 100:
            return create_error_response("Invalid limit parameter", 400,
                                       "Parameter 'limit' must be between 1 and 100")

        # The same paging as for books
        result = paginate_data(authors, page, limit)
        response = jsonify(result)
        
        # The Link header for paging, as in /books
        links = []
        # url_for takes 'blueprint_name.function_name'
        base_url = url_for('authors_api.authors_collection', _external=True)
        pagination_info = response.get_json()['pagination']

        if pagination_info['has_next']:
            next_url = f'{base_url}?page={page + 1}&limit={limit}'
            links.append(f'<{next_url}>; rel="next"')
            
        if pagination_info['has_previous']:
            prev_url = f'{base_url}?page={page - 1}&limit={limit}'
            links.append(f'<{prev_url}>; rel="prev"')
            
        if links:
            response.headers['Link'] = ', '.join(links)
            
        return response, 200
    
    elif request.method == 'POST':
        # Call the idempotent function: the decorator handles the key and the cache
        return create_author()

# POST, idempotent
@idempotent  # from utils.py: requires Idempotency-Key
def create_author():
    """Creates an author (idempotent through Idempotency-Key)."""
    try:
        data = request.get_json()
    except Exception:
        return create_error_response("Invalid JSON", 400)
    
    is_valid, error_msg = validate_author_data(data)
    if not is_valid:
        return create_error_response("Validation error", 400, error_msg)
    
    author_id = str(uuid.uuid4())
    author = {
        "id": author_id, 
        "name": data['name'].strip(), 
        "created_at": datetime.now().isoformat(), 
        "updated_at": datetime.now().isoformat()
    }
    if 'bio' in data and isinstance(data['bio'], str):
        author['bio'] = data['bio'].strip()
    if 'birth_year' in data and isinstance(data['birth_year'], int):
        author['birth_year'] = data['birth_year']
    author['etag'] = generate_etag(author)
    
    # Phase 1: no snapshot needed (a new resource), but try/except keeps the write atomic
    try:
        # Phase 2: store it
        authors[author_id] = author
        
        # Commit: success
        response = jsonify(author)
        response.headers['Location'] = url_for('authors_api.author_resource', author_id=author_id, _external=True)
        return response, 201
        
    except Exception as e:
        # Phase 3: roll back; nothing was stored, the state is unchanged
        return create_error_response(
            "Transaction failed",
            500,
            f"Error during author creation: {str(e)}. No changes applied."
        )

@authors_bp.route('/<author_id>', methods=['GET', 'PUT', 'PATCH', 'DELETE'])
def author_resource(author_id):
    """
    GET /authors/{id} - returns an author
    PUT /authors/{id} - replaces an author
    PATCH /authors/{id} - updates part of an author
    DELETE /authors/{id} - deletes an author
    """
    if author_id not in authors:
        return create_error_response("Author not found", 404, 
                                   f"Author with id '{author_id}' does not exist")
    
    if request.method == 'GET':
        author = authors[author_id]
        response = jsonify(author)
        response.headers['ETag'] = f'"{author["etag"]}"'
        return response, 200
    
    elif request.method == 'PUT':
        return update_author_put(author_id)
    
    elif request.method == 'PATCH':
        return update_author_patch(author_id)
    
    elif request.method == 'DELETE':
        return delete_author(author_id)


@etag_precondition_check(resource_collection=authors, required=True)
def update_author_put(author_id):
    """PUT /authors/{id}: requires an ETag; atomic."""
    try:
        data = request.get_json()
    except Exception:
        return create_error_response("Invalid JSON", 400)

    is_valid, error_msg = validate_author_data(data)
    if not is_valid:
        return create_error_response("Validation error", 400, error_msg)

    current_author = deepcopy(authors[author_id])  # Phase 1: snapshot the current resource

    try:
        # Phase 2: apply the update
        updated_author = {
            "id": author_id,
            "name": data['name'].strip(),
            "created_at": current_author['created_at'],
            "updated_at": datetime.now().isoformat()
        }
        if 'bio' in data:
            updated_author['bio'] = data['bio'].strip() if isinstance(data['bio'], str) else ''
        if 'birth_year' in data:
            updated_author['birth_year'] = data['birth_year'] if isinstance(data['birth_year'], int) else None

        updated_author['etag'] = generate_etag(updated_author)
        authors[author_id] = updated_author

        # Commit: success
        response = jsonify(updated_author)
        response.headers['ETag'] = f'"{updated_author["etag"]}"'
        return response, 200
        
    except Exception as e:
        # Phase 3: roll back the resource
        authors[author_id] = current_author
        return create_error_response(
            "Transaction failed",
            500,
            f"Error during author update: {str(e)}. Author state rolled back."
        )

@etag_precondition_check(resource_collection=authors, required=False)
@idempotent_patch # requires Idempotency-Key
def update_author_patch(author_id):
    """PATCH /authors/{id}: optional ETag; atomic."""
    try:
        data = request.get_json()
    except Exception:
        return create_error_response("Invalid JSON", 400)

    if not data or not isinstance(data, dict):
        return create_error_response("Request body must be a non-empty JSON object", 400)

    current_author = deepcopy(authors[author_id])  # Phase 1: snapshot the current resource

    try:
        # Phase 2: validate and apply
        validation_errors = []

        updatable_fields = {
            'name': lambda v: isinstance(v, str) and v.strip(),
            'bio': lambda v: isinstance(v, str) or v is None,
            'birth_year': lambda v: isinstance(v, int) or v is None
        }

        for field, value in data.items():
            if field in updatable_fields:
                if updatable_fields[field](value):
                    if value is None:
                        current_author.pop(field, None)
                    else:
                        current_author[field] = value.strip() if isinstance(value, str) else value
                else:
                    validation_errors.append(f"Invalid value for field '{field}'")

        if validation_errors:
            raise ValueError(", ".join(validation_errors))  # Raise, to reach the except block

        # name must not be empty
        if 'name' not in current_author or not current_author.get('name'):
            raise ValueError("Field 'name' cannot be removed or empty")

        current_author['updated_at'] = datetime.now().isoformat()
        current_author['etag'] = generate_etag(current_author)
        authors[author_id] = current_author

        # Commit: success
        response = jsonify(current_author)
        response.headers['ETag'] = f'"{current_author["etag"]}"'
        return response, 200
        
    except ValueError as ve:
        # Validation errors: no rollback needed, the state is unchanged
        return create_error_response("Validation error", 400, str(ve))
    except Exception as e:
        # Phase 3: roll back on any other error
        authors[author_id] = current_author
        return create_error_response(
            "Transaction failed",
            500,
            f"Error during author patch: {str(e)}. Author state rolled back."
        )

@etag_precondition_check(resource_collection=authors, required=False)
def delete_author(author_id):
    """DELETE /authors/{id}: optional ETag; atomic, deleting the author's books too."""
    if author_id not in authors:
        return create_error_response("Author not found", 404, f"Author {author_id} does not exist")
    
    # Phase 1: find and snapshot the affected resources
    current_author = deepcopy(authors[author_id])  # The author's snapshot
    
    # The author's books
    books_to_delete = {book_id: deepcopy(book) for book_id, book in books.items() if book['author_id'] == author_id}
    if not books_to_delete:
        # No books: just delete the author
        try:
            del authors[author_id]
            return '', 204
        except Exception as e:
            authors[author_id] = current_author
            return create_error_response(
                "Transaction failed",
                500,
                f"Error during author deletion: {str(e)}. Author state rolled back."
            )
    
    try:
        # Phase 2: apply atomically
        # Delete the books
        for book_id in books_to_delete:
            del books[book_id]
        
        # Delete the author
        del authors[author_id]
        
        # Commit: success (DELETE returns 204, no body)
        return '', 204
        
    except Exception as e:
        # Phase 3: roll back; restore the author and the books
        authors[author_id] = current_author
        for book_id, snapshot in books_to_delete.items():
            books[book_id] = snapshot
        return create_error_response(
            "Transaction failed",
            500,
            f"Error during author deletion: {str(e)}. Author and books state rolled back."
        )