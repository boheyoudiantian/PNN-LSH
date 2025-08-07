// bplustree_search.h
#ifndef BPLUSTREE_SEARCH_H
#define BPLUSTREE_SEARCH_H

#include <db.h>
#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <vector>
#include <filesystem>
#include <cstring>
#include <cstdlib>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <future>
#include <queue>
#include <condition_variable>
#include <type_traits>
#include <boost/math/distributions/chi_squared.hpp>
#include <hdf5.h>
#include "method.h"  // 声明所需函数：chi_squared_inverse_cdf、read_query_dataset_row、compute_query_points、append_results_to_file

namespace fs = std::filesystem;

const size_t KEYS_PER_PAGE = 300;

// B+树中double键比较函数
inline int double_compare(DB* db, const DBT* a, const DBT* b) {
    if (a->size != sizeof(double) || b->size != sizeof(double)) return 0;
    double da, db_val;
    std::memcpy(&da, a->data, sizeof(double));
    std::memcpy(&db_val, b->data, sizeof(double));
    if (da < db_val) return -1;
    if (da > db_val) return 1;
    return 0;
}

// 简易线程池
class ThreadPool {
public:
    ThreadPool(size_t threads);
    template<class F>
    auto enqueue(F f) -> std::future<typename std::result_of<F()>::type>;
    ~ThreadPool();
    size_t size() const { return workers.size(); }
private:
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;
    std::mutex queue_mutex;
    std::condition_variable condition;
    bool stop;
};

inline ThreadPool::ThreadPool(size_t threads) : stop(false) {
    for (size_t i = 0; i < threads; ++i) {
        workers.emplace_back([this] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(this->queue_mutex);
                    this->condition.wait(lock, [this]{ return this->stop || !this->tasks.empty(); });
                    if (this->stop && this->tasks.empty()) return;
                    task = std::move(this->tasks.front());
                    this->tasks.pop();
                }
                task();
            }
        });
    }
}

template<class F>
auto ThreadPool::enqueue(F f) -> std::future<typename std::result_of<F()>::type> {
    using return_type = typename std::result_of<F()>::type;
    auto task = std::make_shared<std::packaged_task<return_type()>>(f);
    std::future<return_type> res = task->get_future();
    {
        std::unique_lock<std::mutex> lock(queue_mutex);
        if (stop) throw std::runtime_error("enqueue on stopped ThreadPool");
        tasks.emplace([task](){ (*task)(); });
    }
    condition.notify_one();
    return res;
}

inline ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lock(queue_mutex);
        stop = true;
    }
    condition.notify_all();
    for (auto &worker : workers) worker.join();
}

// B+树数据库包装，带双游标
class BPlusTreeDB {
public:
    BPlusTreeDB(const char* dbName);
    ~BPlusTreeDB();
    bool seekLeft(double query);
    bool seekRight(double query);
    bool scanLeft(double lower, int* valueCount, bool& leftExhausted, size_t& left_key_count, std::unordered_set<size_t>& left_accessed_pages);
    bool scanRight(double upper, int* valueCount, bool& rightExhausted, size_t& right_key_count, std::unordered_set<size_t>& right_accessed_pages);
private:
    DB* dbp;
    DBC* cursor_left;
    DBC* cursor_right;
    DBT key;
    DBT data;
};

inline BPlusTreeDB::BPlusTreeDB(const char* dbName) {
    memset(&key, 0, sizeof(DBT));
    memset(&data, 0, sizeof(DBT));
    int ret = db_create(&dbp, NULL, 0);
    if (ret != 0) {
        std::cerr << "数据库创建失败: " << db_strerror(ret) << std::endl;
        exit(1);
    }
    ret = dbp->set_bt_compare(dbp, double_compare);
    if (ret != 0) {
        std::cerr << "设置比较函数失败: " << db_strerror(ret) << std::endl;
        dbp->close(dbp, 0);
        exit(1);
    }
    ret = dbp->open(dbp, NULL, dbName, NULL, DB_BTREE, DB_RDONLY, 0);
    if (ret != 0) {
        std::cerr << "数据库打开失败: " << db_strerror(ret) << std::endl;
        dbp->close(dbp, 0);
        exit(1);
    }
    ret = dbp->cursor(dbp, NULL, &cursor_left, 0);
    if (ret != 0) {
        std::cerr << "左游标创建失败: " << db_strerror(ret) << std::endl;
        dbp->close(dbp, 0);
        exit(1);
    }
    ret = dbp->cursor(dbp, NULL, &cursor_right, 0);
    if (ret != 0) {
        std::cerr << "右游标创建失败: " << db_strerror(ret) << std::endl;
        cursor_left->close(cursor_left);
        dbp->close(dbp, 0);
        exit(1);
    }
}

inline BPlusTreeDB::~BPlusTreeDB() {
    if (cursor_left) cursor_left->close(cursor_left);
    if (cursor_right) cursor_right->close(cursor_right);
    if (dbp) dbp->close(dbp, 0);
}

inline bool BPlusTreeDB::seekLeft(double query) {
    DBT key_set, data_set;
    memset(&key_set, 0, sizeof(DBT));
    memset(&data_set, 0, sizeof(DBT));
    key_set.data = &query;
    key_set.size = sizeof(query);
    int ret = cursor_left->get(cursor_left, &key_set, &data_set, DB_SET_RANGE);
    if (ret == 0) {
        double found_key = *(static_cast<double*>(key_set.data));
        if (found_key > query) {
            ret = cursor_left->get(cursor_left, &key_set, &data_set, DB_PREV);
            if (ret != 0) return false;
        }
        return true;
    } else if (ret == DB_NOTFOUND) {
        ret = cursor_left->get(cursor_left, &key_set, &data_set, DB_LAST);
        return (ret == 0);
    }
    return false;
}

inline bool BPlusTreeDB::seekRight(double query) {
    DBT key_set, data_set;
    memset(&key_set, 0, sizeof(DBT));
    memset(&data_set, 0, sizeof(DBT));
    key_set.data = &query;
    key_set.size = sizeof(query);
    int ret = cursor_right->get(cursor_right, &key_set, &data_set, DB_SET_RANGE);
    if (ret == 0) {
        double found_key = *(static_cast<double*>(key_set.data));
        if (found_key == query) {
            ret = cursor_right->get(cursor_right, &key_set, &data_set, DB_NEXT);
            if (ret != 0) return false;
        } else if (found_key < query) {
            return false;
        }
        return true;
    }
    return false;
}

inline bool BPlusTreeDB::scanLeft(double lower, int* valueCount, bool& leftExhausted, size_t& left_key_count, std::unordered_set<size_t>& left_accessed_pages) {
    if (leftExhausted) return false;
    DBT current_key, current_data;
    memset(&current_key, 0, sizeof(DBT));
    memset(&current_data, 0, sizeof(DBT));
    int ret = cursor_left->get(cursor_left, &current_key, &current_data, DB_CURRENT);
    if (ret == DB_NOTFOUND) { leftExhausted = true; return false; }
    if (ret != 0) return false;
    double current_key_val = *(static_cast<double*>(current_key.data));
    if (current_key_val < lower) return false;
    int current_value = *(static_cast<int*>(current_data.data));
    valueCount[current_value]++;
    ret = cursor_left->get(cursor_left, &current_key, &current_data, DB_PREV);
    if (ret != 0) leftExhausted = true;
    return (ret == 0);
}

inline bool BPlusTreeDB::scanRight(double upper, int* valueCount, bool& rightExhausted, size_t& right_key_count, std::unordered_set<size_t>& right_accessed_pages) {
    if (rightExhausted) return false;
    DBT current_key, current_data;
    memset(&current_key, 0, sizeof(DBT));
    memset(&current_data, 0, sizeof(DBT));
    int ret = cursor_right->get(cursor_right, &current_key, &current_data, DB_CURRENT);
    if (ret == DB_NOTFOUND) { rightExhausted = true; return false; }
    if (ret != 0) return false;
    double current_key_val = *(static_cast<double*>(current_key.data));
    if (current_key_val > upper) return false;
    int current_value = *(static_cast<int*>(current_data.data));
    valueCount[current_value]++;
    ret = cursor_right->get(cursor_right, &current_key, &current_data, DB_NEXT);
    if (ret != 0) rightExhausted = true;
    return (ret == 0);
}

// 线程结果
struct ThreadResult {
    std::vector<int> valueCount_local;
    ThreadResult(int num) : valueCount_local(2 * num, 0) {}
};

// 单树游标状态
struct TreeCursorState {
    double x, currentT, lower, upper;
    bool leftExhausted, rightExhausted;
    size_t left_key_count, right_key_count;
    std::unordered_set<size_t> left_accessed_pages, right_accessed_pages;
    TreeCursorState()
        : x(0.0), currentT(0.0), lower(0.0), upper(0.0),
          leftExhausted(false), rightExhausted(false),
          left_key_count(0), right_key_count(0) {}
};

// 处理子范围
inline ThreadResult process_tree_range(
    const std::vector<BPlusTreeDB*>& dbs,
    std::vector<TreeCursorState>& treeStates,
    int start,
    int end,
    double currentT,
    int num,
    size_t KEYS_PER_PAGE
) {
    ThreadResult tr(num);
    for (int i = start; i < end; ++i) {
        TreeCursorState& state = treeStates[i];
        state.lower = state.x - currentT;
        state.upper = state.x + currentT;
        while (!state.leftExhausted) {
            if (!dbs[i]->scanLeft(state.lower, tr.valueCount_local.data(), state.leftExhausted, state.left_key_count, state.left_accessed_pages))
                break;
        }
        while (!state.rightExhausted) {
            if (!dbs[i]->scanRight(state.upper, tr.valueCount_local.data(), state.rightExhausted, state.right_key_count, state.right_accessed_pages))
                break;
        }
    }
    return tr;
}

// 主范围搜索
inline void multiRangeSearch(
    const std::vector<BPlusTreeDB*>& dbs,
    const double* query_points,
    int* valueCount,
    int numTrees,
    double& w,
    double t,
    const std::string& file_path,
    const std::string& dataset_name,
    double* query,
    double& min_maxdistance,
    std::vector<int>& candidate,
    int threshold_value,
    int num,
    int d,
    double para,
    double* dresult,
    ThreadPool& pool,
    hid_t dataset_id
) {
    std::vector<TreeCursorState> treeStates(numTrees);
    for (int i = 0; i < numTrees; ++i) {
        treeStates[i].x = query_points[i];
        treeStates[i].currentT = t;
        treeStates[i].leftExhausted = !dbs[i]->seekLeft(treeStates[i].x);
        treeStates[i].rightExhausted = !dbs[i]->seekRight(treeStates[i].x);
    }
    auto perform_scan = [&](double stepT) {
        std::vector<std::future<ThreadResult>> futures;
        int per = numTrees / (int)pool.size();
        int rem = numTrees % (int)pool.size();
        int idx = 0;
        for (size_t i = 0; i < pool.size(); ++i) {
            int cnt = per + (i < (size_t)rem ? 1 : 0);
            if (cnt <= 0) break;
            int end = idx + cnt;
            futures.emplace_back(pool.enqueue([=, &dbs, &treeStates](){ return process_tree_range(dbs, treeStates, idx, end, stepT, num, KEYS_PER_PAGE); }));
            idx = end;
        }
        std::vector<int> temp(2 * num, 0);
        for (auto &f : futures) {
            ThreadResult tr = f.get();
            for (int k = 0; k < 2 * num; ++k) temp[k] += tr.valueCount_local[k];
        }
        for (int k = 0; k < 2 * num; ++k) valueCount[k] += temp[k];
        double new_w = para * find_candidates_and_compute_distances(
            file_path, dataset_name, valueCount, threshold_value, num, query, d, candidate, min_maxdistance, dresult, dataset_id
        );
        if (new_w < w) w = new_w;
    };
    double currentT = t;
    while (currentT <= w) { perform_scan(currentT); currentT += t; }
    if (w > t) perform_scan(w);
}

#endif // BPLUSTREE_SEARCH_H
