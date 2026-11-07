#ifndef CENSORCORE_BLOCKING_QUEUE_H
#define CENSORCORE_BLOCKING_QUEUE_H

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

template <typename T>
class BlockingQueue {
public:
    void push(T item) {
        {
            std::lock_guard lock(_mutex);
            _deque.push_back(std::move(item));
        }
        _cv.notify_one();
    }

    // Blocks until an item is available.
    T pop() {
        std::unique_lock lock(_mutex);
        _cv.wait(lock, [this] { return !_deque.empty(); });
        T item = std::move(_deque.front());
        _deque.pop_front();
        return item;
    }

    // Blocks until an item is available or the timeout expires.
    // Returns std::nullopt on timeout.
    template <typename Rep, typename Period>
    std::optional<T> pop(std::chrono::duration<Rep, Period> timeout) {
        std::unique_lock lock(_mutex);
        if (!_cv.wait_for(lock, timeout, [this] { return !_deque.empty(); }))
            return std::nullopt;

        T item = std::move(_deque.front());
        _deque.pop_front();
        return item;
    }

    std::size_t size() const {
        std::lock_guard lock(_mutex);
        return _deque.size();
    }

    bool empty() const {
        std::lock_guard lock(_mutex);
        return _deque.empty();
    }

private:
    std::deque<T> _deque;
    mutable std::mutex _mutex;
    std::condition_variable _cv;
};

#endif //CENSORCORE_BLOCKING_QUEUE_H

