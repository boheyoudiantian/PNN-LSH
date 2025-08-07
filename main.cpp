// main.cpp
#include <iostream>
#include <chrono>
#include <iomanip>
#include "bplustree_search.h"

int main() {

    const std::string name = "audio";
    std::string outputBaseFolder = "/root/autodl-tmp/btree/"+name+"/";
    std::string hdf5_file_path = "/root/autodl-tmp/dataset/"+name+".hdf5";
    std::string vector_file_path = "/root/autodl-tmp/sort/"+name+"/random_vectors.txt";
    const std::string query_name = "Query";
    const std::string data_name = "DataSet";

    const int num = 52387;
    const int d = 192;
    double t = 20000;

    hid_t file_id = H5Fopen(hdf5_file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        std::cerr << "无法打开HDF5文件: " << hdf5_file_path << std::endl;
        return 1;
    }

    hid_t dataset_id = H5Dopen(file_id, data_name.c_str(), H5P_DEFAULT);
    if (dataset_id < 0) {
        std::cerr << "无法打开数据集: " << data_name << std::endl;
        H5Fclose(file_id);
        return 1;
    }

    hid_t query_id = H5Dopen(file_id, query_name.c_str(), H5P_DEFAULT);
    if (query_id < 0) {
        std::cerr << "无法打开查询数据集: " << query_name << std::endl;
        H5Dclose(dataset_id);
        H5Fclose(file_id);
        return 1;
    }

    for (int numTrees = 2; numTrees <= 2; ++numTrees) {
        std::vector<BPlusTreeDB*> dbs;
        dbs.reserve(numTrees);
        for (int i = 0; i < numTrees; ++i) {
            dbs.push_back(new BPlusTreeDB((outputBaseFolder + "btree_" + std::to_string(i) + ".db").c_str()));
        }

        for (int threshold_value = 1; threshold_value <= 1; ++threshold_value) {
            for (double p = 0.9; p <= 0.9; p += 0.01) {
                double para = chi_squared_inverse_cdf(threshold_value, p);
                for (int i = 0; i < 10; ++i) {
                    double w = 1e6;
                    double query[d];
                    double query_point[numTrees];
                    int* valueCount = new int[2 * num]();
                    std::vector<int> candidate;
                    candidate.reserve(num);
                    double min_maxdistance = 1e10;
                    double* dresult = new double[num];
                    std::fill(dresult, dresult + num, 1e6);

                    read_query_dataset_row(hdf5_file_path, query_name, i, query, d, query_id);
                    compute_query_points(vector_file_path, query, numTrees, d, query_point);

                    unsigned int num_threads = std::thread::hardware_concurrency();
                    num_threads = (num_threads == 0 || num_threads > 8? 8 : num_threads);
                    num_threads = std::min(num_threads, (unsigned int)numTrees);
                    ThreadPool pool(num_threads);

                    auto start = std::chrono::high_resolution_clock::now();
                    multiRangeSearch(dbs, query_point, valueCount, numTrees, w, t,
                                    hdf5_file_path, data_name, query,
                                    min_maxdistance, candidate,
                                    threshold_value, num, d, para,
                                    dresult, pool, dataset_id);
                    auto end = std::chrono::high_resolution_clock::now();
                    double elapsed = std::chrono::duration<double>(end - start).count();

                    std::ostringstream oss;
                    oss << "/root/autodl-tmp/result/"+name+"/" << numTrees << "_" << threshold_value << "_" << p;
                    std::string prefix = oss.str();
                    append_results_to_file(prefix + "_result.txt", prefix + "_candidate.txt",
                                           prefix + "_time.txt", i,
                                           dresult, candidate, elapsed,
                                           min_maxdistance, num);

                    delete[] valueCount;
                    delete[] dresult;
                }
            }
        }
        for (auto db : dbs) delete db;
    }

    H5Dclose(dataset_id);
    H5Fclose(file_id);
    return 0;
}
