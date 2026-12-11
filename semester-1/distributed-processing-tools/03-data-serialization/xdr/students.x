/* XDR description of a list of students, compiled by rpcgen into C types
 * (students.h) and encode/decode routines (students_xdr.c). */

/* The Polish university grading scale. */
enum Grade {
    FAIL = 0,                /* 2.0 */
    SATISFACTORY = 1,        /* 3.0 */
    SATISFACTORY_PLUS = 2,   /* 3.5 */
    GOOD = 3,                /* 4.0 */
    GOOD_PLUS = 4,           /* 4.5 */
    VERY_GOOD = 5            /* 5.0 */
};

enum IdKind {
    STUDENT_NUMBER = 1,
    EMAIL = 2
};

/* A discriminated union: the kind says which arm is on the wire. */
union StudentId switch (IdKind kind) {
    case STUDENT_NUMBER:
        unsigned int number;
    case EMAIL:
        string email<>;
    default:
        void;
};

struct Student {
    StudentId id;
    string surname<20>;      /* at most 20 bytes */
    string name<20>;
    Grade grades<>;          /* variable-length array */
};

typedef Student StudentList<>;
