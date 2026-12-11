/* Encode a StudentList with XDR, decode it again and compare field by field.
 *
 * The list is encoded twice: into memory, to print the bytes (XDR puts every
 * item on a 4-byte boundary, big-endian), and into a file given as the first
 * argument (default students.dat), which is then decoded.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "students.h"

static Grade grades1[] = {GOOD, VERY_GOOD, SATISFACTORY_PLUS};
static Grade grades2[] = {VERY_GOOD, VERY_GOOD, GOOD_PLUS, VERY_GOOD};

static StudentList sample(void)
{
    static Student students[2];
    students[0].id.kind = STUDENT_NUMBER;
    students[0].id.StudentId_u.number = 12345;
    students[0].surname = "Kowalski";
    students[0].name = "Jan";
    students[0].grades.grades_len = 3;
    students[0].grades.grades_val = grades1;

    students[1].id.kind = EMAIL;
    students[1].id.StudentId_u.email = "anna.nowak@example.com";
    students[1].surname = "Nowak";
    students[1].name = "Anna";
    students[1].grades.grades_len = 4;
    students[1].grades.grades_val = grades2;

    StudentList list = {.StudentList_len = 2, .StudentList_val = students};
    return list;
}

static int same_student(const Student *a, const Student *b)
{
    if (a->id.kind != b->id.kind) return 0;
    if (a->id.kind == STUDENT_NUMBER && a->id.StudentId_u.number != b->id.StudentId_u.number) return 0;
    if (a->id.kind == EMAIL && strcmp(a->id.StudentId_u.email, b->id.StudentId_u.email) != 0) return 0;
    if (strcmp(a->surname, b->surname) != 0 || strcmp(a->name, b->name) != 0) return 0;
    if (a->grades.grades_len != b->grades.grades_len) return 0;
    for (u_int i = 0; i < a->grades.grades_len; i++)
        if (a->grades.grades_val[i] != b->grades.grades_val[i]) return 0;
    return 1;
}

static void print_student(const Student *s)
{
    if (s->id.kind == STUDENT_NUMBER)
        printf("  %s %s, student number %u, grades:", s->name, s->surname, s->id.StudentId_u.number);
    else
        printf("  %s %s, e-mail %s, grades:", s->name, s->surname, s->id.StudentId_u.email);
    for (u_int i = 0; i < s->grades.grades_len; i++)
        printf(" %d", s->grades.grades_val[i]);
    printf("\n");
}

int main(int argc, char *argv[])
{
    const char *path = argc > 1 ? argv[1] : "students.dat";
    StudentList list = sample();

    /* Encode into memory and show the bytes, one 4-byte unit per group. */
    char bytes[512];
    XDR mem;
    xdrmem_create(&mem, bytes, sizeof bytes, XDR_ENCODE);
    if (!xdr_StudentList(&mem, &list)) {
        fprintf(stderr, "encoding into memory failed\n");
        return 1;
    }
    u_int size = xdr_getpos(&mem);
    xdr_destroy(&mem);
    printf("XDR encoding: %u bytes\n", size);
    for (u_int i = 0; i < size; i++)
        printf("%02x%s", (unsigned char)bytes[i], i % 16 == 15 ? "\n" : i % 4 == 3 ? "  " : "");
    printf("\n");

    /* Encode into a file and decode from it. */
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    XDR xdrs;
    xdrstdio_create(&xdrs, f, XDR_ENCODE);
    int ok = xdr_StudentList(&xdrs, &list);
    xdr_destroy(&xdrs);
    fclose(f);
    if (!ok) { fprintf(stderr, "encoding into %s failed\n", path); return 1; }

    StudentList loaded;
    memset(&loaded, 0, sizeof loaded);      /* XDR_DECODE allocates when pointers are NULL */
    f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    xdrstdio_create(&xdrs, f, XDR_DECODE);
    ok = xdr_StudentList(&xdrs, &loaded);
    xdr_destroy(&xdrs);
    fclose(f);
    if (!ok) { fprintf(stderr, "decoding %s failed\n", path); return 1; }

    printf("decoded %u students from %s:\n", loaded.StudentList_len, path);
    int equal = loaded.StudentList_len == list.StudentList_len;
    for (u_int i = 0; i < loaded.StudentList_len; i++) {
        print_student(&loaded.StudentList_val[i]);
        equal = equal && i < list.StudentList_len &&
                same_student(&list.StudentList_val[i], &loaded.StudentList_val[i]);
    }
    xdr_free((xdrproc_t)xdr_StudentList, (char *)&loaded);

    printf("%s\n", equal ? "ok: decoded list equals the original" : "FAIL: decoded list differs");
    return equal ? 0 : 1;
}
