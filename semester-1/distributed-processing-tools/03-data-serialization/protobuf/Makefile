PYTHON ?= python3

all: student_pb2.py

student_pb2.py: student.proto
	protoc --python_out=. $<

test: all
	$(PYTHON) main.py /tmp/students.db

clean:
	rm -f student_pb2.py students.db

.PHONY: all test clean
