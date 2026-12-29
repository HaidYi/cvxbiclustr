# cvxbiclustr in a container.
#
# Build from the repository root (the source tree is the build context):
#   docker build -t cvxbiclustr -f docker/Dockerfile .
# Run the example (writes the result to ./output/president.json):
#   docker run --rm -v "$PWD/output:/output" cvxbiclustr
# Or use the Python API / CLI interactively:
#   docker run --rm -it cvxbiclustr python

FROM python:3.12-slim

# Compiler, CMake and OpenBLAS (OpenMP comes with GCC as libgomp). The OpenMP build of OpenBLAS
# is needed for results that do not depend on the number of cores: the solver keeps its BLAS
# calls single-threaded through OpenMP, which the default pthreads build ignores.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake libopenblas-openmp-dev \
 && rm -rf /var/lib/apt/lists/*

COPY . /src/cvxbiclustr
RUN pip install --no-cache-dir "/src/cvxbiclustr[plot]" \
 && python -c "import cvxbiclustr; print(cvxbiclustr.build_info())"

WORKDIR /output
CMD ["cvxbiclustr", "--data", "/src/cvxbiclustr/data/president.csv", \
     "--gamma", "3,5,10,20,50,100,150,200,500,1000", "--col_knn", "2", "--row_knn", "4", \
     "--tol", "0.001", "--output", "/output/president.json"]
