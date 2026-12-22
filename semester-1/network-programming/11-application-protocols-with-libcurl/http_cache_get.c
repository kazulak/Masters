/*
 * A conditional HTTP GET with a local cache: http_cache_get URL CACHE_FILE
 *
 * The first request downloads the body into CACHE_FILE and keeps the
 * response's ETag in CACHE_FILE.etag. Later requests send that ETag in an
 * If-None-Match header. If the resource has not changed, the server answers
 * 304 Not Modified with no body and the cached copy is used; otherwise the new
 * body replaces it. The body goes to standard output either way, and the
 * outcome to standard error. The same exchange serves the REST API of
 * Internet Technologies (TI 05), where an ETag also guards updates.
 */
#include <ctype.h>
#include <curl/curl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Keeps the value of the ETag response header (headers arrive one per call). */
static size_t on_header(char *line, size_t size, size_t n, void *etag)
{
    size_t len = size * n;
    if (len > 5 && strncasecmp(line, "etag:", 5) == 0) {
        char *start = line + 5, *end = line + len;
        while (start < end && isspace((unsigned char)*start))
            start++;
        while (end > start && isspace((unsigned char)end[-1]))
            end--;
        snprintf(etag, 256, "%.*s", (int)(end - start), start);
    }
    return len;
}

static void copy_to_stdout(const char *path)
{
    FILE *f = fopen(path, "rb");
    char buf[8192];
    size_t n;
    while (f != NULL && (n = fread(buf, 1, sizeof buf, f)) > 0)
        fwrite(buf, 1, n, stdout);
    if (f != NULL)
        fclose(f);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s URL CACHE_FILE\n", argv[0]);
        return 2;
    }
    const char *url = argv[1], *cache = argv[2];
    char etag_path[4096], tmp_path[4096], cached_etag[256] = "", new_etag[256] = "";
    snprintf(etag_path, sizeof etag_path, "%s.etag", cache);
    snprintf(tmp_path, sizeof tmp_path, "%s.part", cache);

    FILE *f = fopen(etag_path, "r");
    if (f != NULL) {
        if (fgets(cached_etag, sizeof cached_etag, f) == NULL)
            cached_etag[0] = '\0';
        cached_etag[strcspn(cached_etag, "\n")] = '\0';
        fclose(f);
    }

    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *curl = curl_easy_init();
    FILE *body = fopen(tmp_path, "wb");
    if (curl == NULL || body == NULL) {
        perror("setup");
        return 1;
    }
    struct curl_slist *headers = NULL;
    char condition[300];
    if (cached_etag[0] != '\0') {
        snprintf(condition, sizeof condition, "If-None-Match: %s", cached_etag);
        headers = curl_slist_append(headers, condition);
    }
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, body);        /* default callback: fwrite */
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, on_header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, new_etag);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 10L);

    CURLcode rc = curl_easy_perform(curl);
    fclose(body);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    int result = 0;
    if (rc != CURLE_OK) {
        fprintf(stderr, "%s: %s\n", url, curl_easy_strerror(rc));
        result = 1;
    } else if (status == 304) {
        fprintf(stderr, "304 Not Modified: using the cached copy (ETag %s)\n", cached_etag);
        copy_to_stdout(cache);
    } else if (status == 200) {
        if (rename(tmp_path, cache) != 0) {
            perror(cache);
            result = 1;
        } else {
            f = fopen(etag_path, "w");
            if (f != NULL) {
                fprintf(f, "%s\n", new_etag);
                fclose(f);
            }
            fprintf(stderr, "200 OK: stored (ETag %s)\n", new_etag[0] ? new_etag : "none");
            copy_to_stdout(cache);
        }
    } else {
        fprintf(stderr, "%s: HTTP status %ld\n", url, status);
        result = 1;
    }
    remove(tmp_path);                                         /* no-op after a rename */
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    curl_global_cleanup();
    return result;
}
