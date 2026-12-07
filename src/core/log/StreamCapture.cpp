// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "core/log/StreamCapture.hpp"

#include <cerrno>
#include <chrono>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

namespace mimirmind::core::log {

namespace {

std::int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

void writeAll(int fd, const char* p, std::size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return;   // target gone: keep capturing, drop the copy
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
}

} // namespace

StreamCapture::StreamCapture(int fd, char stream, std::shared_ptr<LogRing> ring)
    : _fd(fd), _stream(stream), _ring(std::move(ring)) {
    int p[2];
    if (_ring == nullptr || ::pipe2(p, O_CLOEXEC) != 0) {
        return;
    }
#ifdef F_SETPIPE_SZ
    (void)::fcntl(p[1], F_SETPIPE_SZ, 1 << 20);
#endif
    _origFd = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (_origFd < 0 || ::dup2(p[1], fd) < 0) {
        ::close(p[0]);
        ::close(p[1]);
        if (_origFd >= 0) ::close(_origFd);
        _origFd = -1;
        return;
    }
    ::close(p[1]);   // fd now holds the only write end
    _readFd = p[0];
    _thread = std::thread([this] { run(); });
}

StreamCapture::~StreamCapture() {
    if (!_thread.joinable()) {
        return;
    }
    // Point the fd back at its original target: that closes the last write
    // end of the pipe, so the reader drains what is left and sees EOF.
    ::dup2(_origFd, _fd);
    _thread.join();
    ::close(_readFd);
    ::close(_origFd);
}

void StreamCapture::run() {
    std::string partial;
    char        buf[65536];
    while (true) {
        const ssize_t n = ::read(_readFd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) {
            break;   // EOF: every write end closed
        }
        writeAll(_origFd, buf, static_cast<std::size_t>(n));
        partial.append(buf, static_cast<std::size_t>(n));
        emit(partial, false);
    }
    emit(partial, true);
}

void StreamCapture::emit(std::string& partial, bool flushAll) {
    const std::int64_t t     = nowMs();
    std::size_t        start = 0;
    while (true) {
        const std::size_t nl = partial.find('\n', start);
        if (nl == std::string::npos) {
            break;
        }
        std::size_t end = nl;
        if (end > start && partial[end - 1] == '\r') --end;
        for (std::size_t p = start; p < end; p += kMaxLine) {
            _ring->append(std::string_view{partial}.substr(p, std::min(kMaxLine, end - p)), _stream, t);
        }
        if (end == start) {
            _ring->append({}, _stream, t);
        }
        start = nl + 1;
    }
    partial.erase(0, start);
    while (partial.size() >= kMaxLine) {   // a very long line without newline
        _ring->append(std::string_view{partial}.substr(0, kMaxLine), _stream, t);
        partial.erase(0, kMaxLine);
    }
    if (flushAll && !partial.empty()) {
        _ring->append(partial, _stream, t);
        partial.clear();
    }
}

} // namespace mimirmind::core::log
