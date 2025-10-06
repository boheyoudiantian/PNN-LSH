# PNN-LSH
**Project Title**



**A concise title and description of your project.**



**Overview**



**We provide versions of PNN-LSH for external memory construction and querying.This repository contains the implementation code for our research on uncertain multi-range search based on B+ trees. The core functionality includes:**



**- Building and querying B+ tree indexes (`bplustree\_search.h`)** 

**- Loading HDF5 datasets and performing random hash projection and sorting (`build.cpp`)**

**- Executing multi-threaded parallel range search (`main.cpp`)** 

**- Utility functions for reading query vectors, computing candidates, and distances (`method.h`)** 



**Directory Structure**



**```**

**├── bplustree\_search.h      # Implements B+ tree cursor and multi-range search**

**├── method.h                # Utility functions: data loading, hashing, distance computation**

**├── main.cpp                # Main entry: parameter setup, search loop**

**└── build.cpp               # Hash projection and sorting implementation**

**```**



**Environment Requirements**



**- Compiler: C++17-compliant (e.g., `g++`, `clang++`)**

**- Dependencies:**

  **- \[Berkeley DB](https://www.oracle.com/database/technologies/related/berkeleydb.html)**

  **- Boost Math (`libboost-math-dev`)**

  **- HDF5 C++ (`libhdf5-dev`, `libhdf5-cpp-headers`)**





**Compile with g++**

**g++ -std=c++17 \\**

    **-I/usr/include/hdf5/serial \\**

    **-I/usr/include/boost \\**

    **-o multi\_search main.cpp build.cpp \\**

    **-lhdf5\_cpp -lhdf5 -lboost\_math\_tr1 -ldb**

**```**



**Using CMake (Optional)**

**```bash**

**mkdir build \&\& cd build**

**cmake ..**

**make**

**```**



 **Usage**



**```bash**

**./multi\_search**

**```**



**- The program outputs results to files named like `\*\_result.txt`, `\*\_candidate.txt`, `\*\_time.txt` in the configured directory.**

**- Input paths and parameters (such as dataset prefix, number of trees, thresholds, etc.) can be modified directly in `main.cpp`.**



**Configuration Parameters**



**- `name`: Dataset prefix (e.g., `audio`, `mnist`)**

**- `numTrees`: Number of B+ trees**

**- `threshold\_value`, `p`: Parameters for the chi-squared distribution**

**- `t`: Range search step**



audio: http://cs.princeton.edu/cass/audio.tar.gz

sun: http://groups.csail.mit.edu/vision/SUN/

enron: http://www.cs.cmu.edu/enron/

sift: http://corpus-texmex.irisa.fr/

msong: http://labrosa.ee.columbia.edu/millionsong/

deep: https://big-ann-benchmarks.com/





