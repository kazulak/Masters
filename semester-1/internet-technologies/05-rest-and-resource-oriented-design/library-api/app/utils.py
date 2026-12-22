import hashlib
import uuid
from datetime import datetime
from functools import wraps
from flask import jsonify, request

from .data import authors, books, idempotency_keys

def generate_etag(data):
    """Computes an ETag from the resource data."""
    content = str(sorted(data.items())) if isinstance(data, dict) else str(data)
    return hashlib.md5(content.encode()).hexdigest()[:16]

'''def etag_precondition_check(resource_collection, required=False):
    """Decorator that checks ETag preconditions (If-Match, If-None-Match)."""
    def decorator(func):
        @wraps(func)
        def wrapper(book_id=None, author_id=None):
            resource_id = book_id if book_id else author_id
            if resource_id not in resource_collection:
                return create_error_response("Not Found", 404, f"Resource with id '{resource_id}' not found.")

            resource = resource_collection[resource_id]
            current_etag = f'"{resource["etag"]}"'

            if_match = request.headers.get('If-Match')
            if_none_match = request.headers.get('If-None-Match')

            if required and not if_match:
                return create_error_response("Precondition Required", 428, "If-Match header is required for this operation.")

            if if_match and if_match != current_etag:
                return create_error_response("Precondition Failed", 412, "ETag does not match the current version of the resource.")

            if if_none_match and if_none_match == current_etag:
                return jsonify(resource), 304  # Not Modified

            return func(book_id=book_id, author_id=author_id)
        return wrapper
    return decorator'''

def etag_precondition_check(resource_collection, required=False):
    """Decorator that checks ETag preconditions (If-Match, If-None-Match)."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Take resource_id from view_args (the route parameters)
            view_args = getattr(request, 'view_args', {})
            resource_id = None
            for key, value in view_args.items():
                if isinstance(value, str) and value:  # the first non-empty string (usually the id)
                    resource_id = value
                    break
            
            if not resource_id:
                return create_error_response("Bad Request", 400, "No resource ID found in route parameters.")

            if resource_id not in resource_collection:
                return create_error_response("Not Found", 404, f"Resource with id '{resource_id}' not found.")

            resource = resource_collection[resource_id]
            current_etag_raw = resource["etag"]  # the raw ETag, without quotes

            # Strip quotes from the client's headers
            if_match = (request.headers.get('If-Match') or '').strip('"')
            if_none_match = (request.headers.get('If-None-Match') or '').strip('"')

            if required and not if_match:
                err = create_error_response("Precondition Required", 428, "If-Match header is required for this operation.")
                # A tuple or a Response
                if isinstance(err, tuple):
                    err[0].headers['ETag'] = f'"{current_etag_raw}"'
                    return err
                else:
                    err.headers['ETag'] = f'"{current_etag_raw}"'
                    return err

            if if_match and if_match != current_etag_raw:
                err = create_error_response("Precondition Failed", 412, "ETag does not match the current version of the resource.")
                # A tuple or a Response
                if isinstance(err, tuple):
                    err[0].headers['ETag'] = f'"{current_etag_raw}"'
                    return err
                else:
                    err.headers['ETag'] = f'"{current_etag_raw}"'
                    return err

            if if_none_match and if_none_match == current_etag_raw:
                resp = jsonify(resource)
                resp.status_code = 304  # Not Modified
                return resp

            # Pass it on
            return func(*args, **kwargs)
        return wrapper
    return decorator

'''def create_book_with_etag(book_data, book_id=None):
    """Creates a book with its ETag."""
    if book_id is None:
        book_id = str(uuid.uuid4())

    # Drop any etag from the input
    clean_data = {k: v for k, v in book_data.items() if k != 'etag'}

    book = {
        **clean_data,
        "id": book_id,
        "updated_at": datetime.now().isoformat()
    }

    # Compute the ETag from the clean data
    book["etag"] = generate_etag(book)
    return book'''

def validate_author_data(data):
    """Validates author data."""
    if not data:
        return False, "Request body is required"

    if not isinstance(data, dict):
        return False, "Request body must be a JSON object"

    if 'name' not in data:
        return False, "Field 'name' is required"

    if not isinstance(data['name'], str) or not data['name'].strip():
        return False, "Field 'name' must be a non-empty string"

    return True, None


def create_error_response(message, code, details=None):
    """Builds a standard error response."""
    error_data = {
        "error": message,
        "code": code
    }
    if details:
        error_data["details"] = details

    return jsonify(error_data), code


def validate_book_data(data):
    """Validates book data."""
    if not data:
        return False, "Request body is required"

    if not isinstance(data, dict):
        return False, "Request body must be a JSON object"

    required_fields = ['title', 'author_id']
    for field in required_fields:
        if field not in data:
            return False, f"Field '{field}' is required"

    if not isinstance(data['title'], str) or not data['title'].strip():
        return False, "Field 'title' must be a non-empty string"

    if not isinstance(data['author_id'], str) or not data['author_id'].strip():
        return False, "Field 'author_id' must be a non-empty string"

    # The author must exist
    if data['author_id'] not in authors:
        return False, f"Author with id '{data['author_id']}' does not exist"

    # Validate the optional fields
    if 'copies' in data:
        if not isinstance(data['copies'], int) or data['copies'] < 0:
            return False, "Field 'copies' must be a non-negative integer"

    if 'isbn' in data:
        if not isinstance(data['isbn'], str) or not data['isbn'].strip():
            return False, "Field 'isbn' must be a non-empty string"

    if 'publication_year' in data:
        if not isinstance(data['publication_year'], int) or data['publication_year'] < 0:
            return False, "Field 'publication_year' must be a positive integer"

    return True, None


def paginate_data(data_dict, page, limit):
    """Pages a dictionary of resources."""
    # A list sorted by id, for a stable order
    all_items = sorted(data_dict.values(), key=lambda x: x['id'])
    total = len(all_items)

    # The indexes
    start_index = (page - 1) * limit
    end_index = start_index + limit

    # The requested page
    paginated_items = all_items[start_index:end_index]

    # Paging information
    pagination_info = {
        'total_items': total,
        'total_pages': (total + limit - 1) // limit,
        'current_page': page,
        'page_size': limit,
        'has_next': end_index < total,
        'has_previous': start_index > 0
    }

    return {
        "data": paginated_items,
        "pagination": pagination_info
    }

def idempotent(func):
    """Decorator for idempotent POST."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        idempotency_key = request.headers.get('Idempotency-Key')
        if not idempotency_key:
            err_response = create_error_response("Idempotency-Key header is required", 400)
            return err_response # Tuple

        if idempotency_key in idempotency_keys:
            cached_data, status_code = idempotency_keys[idempotency_key]
            cached_response = jsonify(cached_data)
            return cached_response, status_code

        # Call func and accept either return format
        func_result = func(*args, **kwargs)
        if isinstance(func_result, tuple):
            response, status_code = func_result
        else:
            # A bare Response (older code): assume 200
            response = func_result
            status_code = getattr(response, 'status_code', 200)
        
        # Store only on success
        if 200 <= status_code < 300:
            cache_data = response.get_json() if hasattr(response, 'get_json') else {}
            idempotency_keys[idempotency_key] = (cache_data, status_code)
            
        return response, status_code
    return wrapper

'''def idempotent(func):
    """Decorator for idempotent POST."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        idempotency_key = request.headers.get('Idempotency-Key')
        if not idempotency_key:
            return create_error_response("Idempotency-Key header is required", 400), 400
        if idempotency_key in idempotency_keys:
            response, status_code = idempotency_keys[idempotency_key]
            return jsonify(response), status_code

        response, status_code = func(*args, **kwargs)
        
        # Store the response only when the operation succeeded (status 2xx)
        if 200 <= status_code < 300:
            idempotency_keys[idempotency_key] = (response.get_json(), status_code)
            
        return response, status_code
    return wrapper'''

def idempotent_patch(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Take resource_id from view_args (author_id, book_id or order_id)
        view_args = getattr(request, 'view_args', {})
        resource_id = None
        for key, value in view_args.items():
            if isinstance(value, str) and value:
                resource_id = value
                break
        
        idempotency_key = request.headers.get('Idempotency-Key')
        if not idempotency_key:
            err_response = create_error_response("Idempotency-Key header is required", 400)
            return err_response  # a tuple, as in idempotent
        
        # full_key is patch_<resourceId>_<key>, or just the key as a fallback
        full_key = f"patch_{resource_id}_{idempotency_key}" if resource_id else f"patch_{idempotency_key}"
        
        if full_key in idempotency_keys:
            cached_data, status_code = idempotency_keys[full_key]
            cached_response = jsonify(cached_data)
            return cached_response, status_code

        # Call func and accept either return format (as in idempotent)
        func_result = func(*args, **kwargs)
        if isinstance(func_result, tuple):
            response, status_code = func_result
        else:
            response = func_result
            status_code = getattr(response, 'status_code', 200)
        
        # Store only on success
        if 200 <= status_code < 300:
            cache_data = response.get_json() if hasattr(response, 'get_json') else {}
            idempotency_keys[full_key] = (cache_data, status_code)
            
        return response, status_code
    return wrapper

# A wrapper that requires the idempotency key; the one above also works without the header
'''def idempotent_patch(func):
    """Decorator for idempotent PATCH (requires Idempotency-Key)."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Take resource_id (authors and books)
        resource_id = kwargs.get('author_id') or kwargs.get('book_id')
        if not resource_id:
            return create_error_response("Resource ID is required", 400)

        idempotency_key = request.headers.get('Idempotency-Key')
        if not idempotency_key:  # The key is required, as for POST
            return create_error_response("Idempotency-Key header is required", 400)

        full_key = f"patch_{resource_id}_{idempotency_key}"  # unique: type + id + key
        if full_key in idempotency_keys:
            response_data, status_code = idempotency_keys[full_key]
            return jsonify(response_data), status_code

        # Handle the request
        response, status_code = func(*args, **kwargs)
        
        # Cache it only on success
        if 200 <= status_code < 300:
            response_data = response.get_json() if hasattr(response, 'get_json') else {}
            idempotency_keys[full_key] = (response_data, status_code)
            
        return response, status_code
    return wrapper
'''
def validate_batch_update_data(data):
    """Validates a bulk book update."""
    if not isinstance(data, dict):
        return False, "Request body must be a JSON object"

    book_ids = data.get('bookIds')
    updates = data.get('updates')

    if not isinstance(book_ids, list) or not book_ids:
        return False, "Field 'bookIds' must be a non-empty list"

    if not isinstance(updates, dict) or not updates:
        return False, "Field 'updates' must be a non-empty dictionary"

    # Every book id must exist
    for book_id in book_ids:
        if book_id not in books:
            return False, f"Book with id '{book_id}' not found"

    # Validate the fields to update
    updatable_fields = {
        'title': lambda v: isinstance(v, str) and v.strip(),
        'author_id': lambda v: isinstance(v, str) and v.strip() and v in authors,
        'copies': lambda v: isinstance(v, int) and v >= 0,
        'isbn': lambda v: isinstance(v, str) or v is None,
        'publication_year': lambda v: isinstance(v, int) or v is None,
        'description': lambda v: isinstance(v, str) or v is None
    }

    for field, value in updates.items():
        if field not in updatable_fields:
            return False, f"Field '{field}' cannot be updated"
        if not updatable_fields[field](value):
            return False, f"Invalid value for field '{field}'"

    return True, None