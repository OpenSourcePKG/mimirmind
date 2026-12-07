// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

// Hugin — mimirmind's adaptation companion (roadmap 7). This binary is the
// MCP server Claude talks to over stdio. stdout carries ONLY protocol
// messages; every log line goes to stderr.

#include "hugin/ForwardTools.hpp"
#include "hugin/InspectTools.hpp"
#include "hugin/McpServer.hpp"
#include "hugin/McpSocketDaemon.hpp"
#include "core/log/LogRing.hpp"
#include "core/log/StreamCapture.hpp"
#include "hugin/RuneStaging.hpp"
#include "hugin/SurgeryTools.hpp"
#include "hugin/TrainTools.hpp"

#include <csignal>
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <iostream>
#include <string>
#include <string_view>

#include <unistd.h>

namespace {

constexpr const char* kVersion = "0.9.0";

volatile std::sig_atomic_t gStop = 0;

void onStopSignal(int) { gStop = 1; }

void usage() {
    std::cerr << "usage: hugin [--model <file.gguf | nvfp4-checkpoint-dir>] [--tokenizer-gguf <file.gguf>]\n"
                 "             [--rune-dir <dir>]   (staged/committed/rejected runes + audit; default ./runes)\n"
                 "             [--single-engine]    (hold base OR rune variant, never both: models too large\n"
                 "                                   for two resident copies; each switch reloads)\n"
                 "             [--attach <socket>]  (run on the live engine's weights: its models[].sharedWeights\n"
                 "                                   socket; read-only, no second copy)\n"
                 "             [--attach-min-free-gib <n>] (refuse to attach below n GiB MemAvailable; default 8)\n"
                 "             [--listen <socket>]  (daemon: serve the same JSON-RPC on a Unix socket instead of\n"
                 "                                   stdio; engines load on the first call)\n"
                 "             [--idle-release-seconds <n>] (daemon: drop the engines after n s without a\n"
                 "                                   call; default 600, 0 = keep)\n"
                 "  Runs an MCP server on stdin/stdout (newline-delimited JSON-RPC 2.0).\n"
                 "  Register with Claude Code, e.g.:\n"
                 "    claude mcp add hugin -- /path/to/hugin --model /path/to/model.gguf\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model;
    std::string tokenizerGguf;
    std::string runeDir = "runes";
    bool        singleEngine = false;
    std::string attachSocket;
    double      attachMinFreeGiB = 8.0;
    std::string listenSocket;
    long long   idleReleaseSeconds = 600;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model = argv[++i];
        } else if (a == "--tokenizer-gguf" && i + 1 < argc) {
            tokenizerGguf = argv[++i];
        } else if (a == "--rune-dir" && i + 1 < argc) {
            runeDir = argv[++i];
        } else if (a == "--single-engine") {
            singleEngine = true;
        } else if (a == "--attach" && i + 1 < argc) {
            attachSocket = argv[++i];
        } else if (a == "--attach-min-free-gib" && i + 1 < argc) {
            attachMinFreeGiB = std::stod(argv[++i]);
        } else if (a == "--listen" && i + 1 < argc) {
            listenSocket = argv[++i];
        } else if (a == "--idle-release-seconds" && i + 1 < argc) {
            idleReleaseSeconds = std::stoll(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::cerr << "hugin: unknown argument '" << a << "'\n";
            usage();
            return 2;
        }
    }

    // The engine is linked in (forward tools) and parts of it print to
    // stdout. stdout must carry ONLY protocol messages, so the protocol gets
    // a private duplicate of fd 1 and fd 1 itself is pointed at stderr.
    std::fflush(stdout);
    const int protoFd = ::dup(STDOUT_FILENO);
    if (protoFd < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        std::cerr << "hugin: fatal: cannot isolate stdout\n";
        return 1;
    }
    std::ofstream proto("/proc/self/fd/" + std::to_string(protoFd));
    if (!proto) {
        std::cerr << "hugin: fatal: cannot open protocol stream\n";
        return 1;
    }

    // 8.34.13 — daemon mode keeps its stderr (and the engine's stdout,
    // which points there) in memory for the admin live log view.
    std::shared_ptr<mimirmind::core::log::LogRing>      logRing;
    std::unique_ptr<mimirmind::core::log::StreamCapture> capture;
    if (!listenSocket.empty()) {
        logRing = std::make_shared<mimirmind::core::log::LogRing>(5000);
        capture = std::make_unique<mimirmind::core::log::StreamCapture>(STDERR_FILENO, 'e', logRing);
        if (capture->active()) {
            ::dup2(STDERR_FILENO, STDOUT_FILENO);
        }
    }

    try {
        mimirmind::hugin::McpServer    server{"hugin", kVersion};
        mimirmind::hugin::InspectTools inspect{model, tokenizerGguf};
        mimirmind::hugin::ForwardTools forwardTools{[&inspect] {
            return mimirmind::hugin::ForwardTools::Target{inspect.modelPath(), inspect.tokenizerGguf()};
        }};
        forwardTools.setSingleEngine(singleEngine);
        forwardTools.setAttach(attachSocket, attachMinFreeGiB);
        mimirmind::hugin::SurgeryTools surgery{forwardTools};
        mimirmind::hugin::RuneStaging  staging{forwardTools, surgery, runeDir, kVersion};
        mimirmind::hugin::TrainTools   training{forwardTools, staging};
        inspect.registerOn(server);
        forwardTools.registerOn(server);
        surgery.registerOn(server);
        staging.registerOn(server);
        training.registerOn(server);
        if (!listenSocket.empty()) {
            std::signal(SIGTERM, onStopSignal);
            std::signal(SIGINT, onStopSignal);
            std::signal(SIGPIPE, SIG_IGN);
            mimirmind::hugin::McpSocketDaemon daemon{
                server, forwardTools,
                {.socketPath = listenSocket, .idleReleaseSeconds = idleReleaseSeconds, .logRing = logRing}};
            std::cerr << "hugin " << kVersion << ": daemon mode"
                      << (model.empty() ? std::string{} : " (model '" + model + "')") << "\n";
            daemon.run([] { return gStop != 0; });
            return 0;
        }
        std::cerr << "hugin " << kVersion << ": MCP server ready on stdio"
                  << (model.empty() ? std::string{} : " (model '" + model + "')") << "\n";
        server.run(std::cin, proto);
    } catch (const std::exception& e) {
        std::cerr << "hugin: fatal: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
