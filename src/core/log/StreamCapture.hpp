// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/log/LogRing.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace mimirmind::core::log {

/**
 * Tees a process file descriptor (stderr / stdout) into a LogRing for the
 * admin live log view (roadmap 8.34.13). The fd is redirected into a pipe;
 * a reader thread writes every byte unchanged to the original target (so
 * `docker logs`, files and terminals see exactly what they saw before) and
 * splits the stream into lines for the ring.
 *
 * Covers everything written to the fd: the logger, std::cerr / printf and
 * library messages. The reader never blocks on the ring; a writer only
 * blocks when the original target blocks (as before) or the 1 MiB pipe is
 * full.
 *
 * Destruction restores the original fd and drains the pipe. Errors at start
 * leave the fd untouched (`active()` false).
 */
class StreamCapture {
public:
    StreamCapture(int fd, char stream, std::shared_ptr<LogRing> ring);
    ~StreamCapture();

    StreamCapture(const StreamCapture&)            = delete;
    StreamCapture& operator=(const StreamCapture&) = delete;

    [[nodiscard]] bool active() const noexcept { return _thread.joinable(); }

    /// Longest line kept in the ring (longer ones are split).
    static constexpr std::size_t kMaxLine = 16 * 1024;

private:
    void run();
    void emit(std::string& partial, bool flushAll);

    int                      _fd;
    char                     _stream;
    std::shared_ptr<LogRing> _ring;
    int                      _origFd{-1};
    int                      _readFd{-1};
    std::thread              _thread;
};

} // namespace mimirmind::core::log
