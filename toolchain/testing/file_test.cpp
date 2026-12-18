// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_DRIVER_DRIVER_FILE_TEST_BASE_H_
#define CARBON_TOOLCHAIN_DRIVER_DRIVER_FILE_TEST_BASE_H_

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/strings/str_replace.h"
#include "common/check.h"
#include "common/error.h"
#include "common/string_helpers.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "testing/file_test/autoupdate.h"
#include "testing/file_test/file_test_base.h"
#include "toolchain/driver/driver.h"

namespace Carbon::Testing {
namespace {

// Adds a file to the fs.
static auto AddFile(llvm::vfs::InMemoryFileSystem& fs, llvm::StringRef path)
    -> ErrorOr<Success> {
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file =
      llvm::MemoryBuffer::getFile(path);
  if (file.getError()) {
    return ErrorBuilder() << "Getting `" << path
                          << "`: " << file.getError().message();
  }
  if (!fs.addFile(path, /*ModificationTime=*/0, std::move(*file))) {
    return ErrorBuilder() << "Duplicate file: `" << path << "`";
  }
  return Success();
}

struct SharedTestData {
  // The toolchain install information.
  InstallPaths installation;

  // Files in the prelude.
  llvm::SmallVector<std::string> prelude_files;

  // Files in core not in the prelude.
  llvm::SmallVector<std::string> core_files;

  // The installed files that tests can use.
  llvm::IntrusiveRefCntPtr<llvm::vfs::InMemoryFileSystem> file_system =
      new llvm::vfs::InMemoryFileSystem();
};

static auto GetSharedTestData(llvm::StringRef exe_path)
    -> const SharedTestData* {
  static ErrorOr<SharedTestData> data = [&]() -> ErrorOr<SharedTestData> {
    SharedTestData data = {.installation =
                               InstallPaths::MakeForBazelRunfiles(exe_path)};
    CARBON_ASSIGN_OR_RETURN(data.prelude_files,
                            data.installation.ReadPreludeManifest());
    for (const auto& file : data.prelude_files) {
      CARBON_RETURN_IF_ERROR(AddFile(*data.file_system, file));
    }

    CARBON_ASSIGN_OR_RETURN(data.core_files,
                            data.installation.ReadCarbonCoreManifest());
    for (const auto& file : data.core_files) {
      CARBON_RETURN_IF_ERROR(AddFile(*data.file_system, file));
    }

    llvm::SmallVector<std::string> clang_header_files;
    CARBON_ASSIGN_OR_RETURN(clang_header_files,
                            data.installation.ReadClangHeadersManifest());
    for (const auto& file : clang_header_files) {
      CARBON_RETURN_IF_ERROR(AddFile(*data.file_system, file));
    }
    return data;
  }();
  CARBON_CHECK(data.ok(), "{0}", data.error());
  return &*data;
}

// Provides common test support for the driver. This is used by file tests in
// component subdirectories.
class ToolchainFileTest : public FileTestBase {
 public:
  explicit ToolchainFileTest(llvm::StringRef exe_path,
                             llvm::StringRef test_name);

  // Loads files into the VFS and runs the driver.
  auto Run(const llvm::SmallVector<llvm::StringRef>& test_args,
           llvm::IntrusiveRefCntPtr<llvm::vfs::InMemoryFileSystem>& fs,
           FILE* input_stream, llvm::raw_pwrite_stream& output_stream,
           llvm::raw_pwrite_stream& error_stream) const
      -> ErrorOr<RunResult> override;

  // Sets different default flags based on the component being tested.
  auto GetDefaultArgs() const -> llvm::SmallVector<std::string> override;

  auto AddArgsForFilename(llvm::SmallVectorImpl<std::string>& args,
                          llvm::StringRef filename) const -> void override;

  auto GetArgReplacement(llvm::StringRef key) const
      -> std::optional<std::string> override {
    if (key == "core") {
      return PathToString(data_->installation.core_package());
    }
    return std::nullopt;
  }

  // Generally uses the parent implementation, with special handling for lex.
  auto GetDefaultFileRE(llvm::ArrayRef<llvm::StringRef> filenames) const
      -> std::optional<RE2> override;

  // Constructs replacements that can find references to `filenames` in
  // toolchain output.
  auto GetLineNumberReplacements(llvm::ArrayRef<llvm::StringRef> filenames)
      const -> llvm::SmallVector<LineNumberReplacement> override;

  // Generally uses the parent implementation, with special handling for lex and
  // driver.
  auto DoExtraCheckReplacements(std::string& check_line) const -> void override;

  // Do some final tweaks to check line locations.
  auto FinalizeCheckLines(CheckLineArray& check_lines, bool is_stderr) const
      -> void override;

  // Most tests can be run in parallel, but clangd has a global for its logging
  // system so we need language-server tests to be run in serial.
  auto AllowParallelRun() const -> bool override {
    return component_ != "language_server";
  }

 private:
  // The toolchain component subdirectory, such as `lex` or `language_server`.
  const llvm::StringRef component_;
  // The shared test data.
  const SharedTestData* data_;
};

}  // namespace

CARBON_FILE_TEST_FACTORY(ToolchainFileTest)

// Returns the toolchain subdirectory being tested.
static auto GetComponent(llvm::StringRef test_name) -> llvm::StringRef {
  // This handles cases where the toolchain directory may be copied into a
  // repository that doesn't put it at the root.
  auto pos = test_name.find("toolchain/");
  CARBON_CHECK(pos != llvm::StringRef::npos, "{0}", test_name);
  test_name = test_name.drop_front(pos + strlen("toolchain/"));
  test_name = test_name.take_front(test_name.find("/"));
  return test_name;
}

ToolchainFileTest::ToolchainFileTest(llvm::StringRef exe_path,
                                     llvm::StringRef test_name)
    : FileTestBase(test_name),
      component_(GetComponent(test_name)),
      data_(GetSharedTestData(exe_path)) {}

auto ToolchainFileTest::Run(
    const llvm::SmallVector<llvm::StringRef>& test_args,
    llvm::IntrusiveRefCntPtr<llvm::vfs::InMemoryFileSystem>& fs,
    FILE* input_stream, llvm::raw_pwrite_stream& output_stream,
    llvm::raw_pwrite_stream& error_stream) const -> ErrorOr<RunResult> {
  llvm::IntrusiveRefCntPtr<llvm::vfs::OverlayFileSystem> overlay_fs =
      new llvm::vfs::OverlayFileSystem(data_->file_system);
  overlay_fs->pushOverlay(fs);

  llvm::SmallVector<llvm::StringRef> filtered_test_args;
  if (component_ == "check" || component_ == "lower" ||
      component_ == "diagnostics") {
    filtered_test_args.reserve(test_args.size());
    bool found_prelude_flag = false;
    bool found_include_core_flag = false;
    for (auto arg : test_args) {
      bool driver_flag = arg == "--custom-core" || arg == "--no-prelude-import";
      // A flag specified by a test prelude to indicate the intention to include
      // the full production prelude.
      bool full_prelude = arg == "--expect-full-prelude";
      if (driver_flag || full_prelude) {
        found_prelude_flag = true;
      }
      bool include_core = arg == "--include-carbon-core";
      found_include_core_flag |= include_core;
      if (!full_prelude && !include_core) {
        filtered_test_args.push_back(arg);
      }
    }
    if (!found_prelude_flag) {
      return Error(
          "Include a prelude from //toolchain/testing/testdata/min_prelude "
          "to specify what should be imported into the test.");
    }
    // The compile driver includes the carbon-core by default, but we invert
    // this logic for the check and lower phases, meaning we detect the presence
    // of `--include-carbon-core` in the arguments, and unless that is there
    // we automatically append the `--no-include-carbon-core` flag.
    if (!found_include_core_flag) {
      filtered_test_args.push_back("--no-include-carbon-core");
    }
  } else {
    filtered_test_args = test_args;
  }

  // Tests pass `--diagnostic-line-numbers=first`, so the only line number in a
  // frame is its first location row's, which autoupdate rewrites as a
  // `[[@LINE...]]` offset. Adding a `CHECK` line above a diagnostic then
  // doesn't change its frame. A test that sets a snippet or line-number option
  // in its `ARGS` gets the driver's defaults for the other options, which is
  // how toolchain/diagnostics/testdata keeps every line number. This is added
  // here and not in `GetDefaultArgs`, so that a test with its own `ARGS` line
  // still gets it.
  bool chooses_rendering =
      llvm::any_of(filtered_test_args, [](llvm::StringRef arg) {
        return arg == "--diagnostic-snippets" ||
               arg == "--no-diagnostic-snippets" ||
               arg == "--diagnostic-line-numbers" ||
               arg.starts_with("--diagnostic-line-numbers=");
      });
  if (!chooses_rendering) {
    filtered_test_args.insert(filtered_test_args.begin(),
                              "--diagnostic-line-numbers=first");
  }

  // Goldens capture box drawing, which nearly every terminal gets, so that
  // they show the line weights a user sees. A test about the ASCII form asks
  // for `--terminal-unicode=never` in its `ARGS`.
  bool chooses_charset =
      llvm::any_of(filtered_test_args, [](llvm::StringRef arg) {
        return arg.starts_with("--terminal-unicode");
      });
  if (!chooses_charset) {
    filtered_test_args.insert(filtered_test_args.begin(),
                              "--terminal-unicode=always");
  }

  Driver driver(overlay_fs, &data_->installation, input_stream, &output_stream,
                &error_stream);
  auto driver_result = driver.RunCommand(filtered_test_args);
  // If any diagnostics have been produced, add a trailing newline to make the
  // last diagnostic match intermediate diagnostics (that have a newline
  // separator between them). This reduces churn when adding new diagnostics
  // to test cases.
  if (error_stream.tell() > 0) {
    error_stream << '\n';
  }

  RunResult result{
      .success = driver_result.success,
      .per_file_success = std::move(driver_result.per_file_success)};
  // Drop entries that don't look like a file, and entries corresponding to
  // the prelude. Note this can empty out the list.
  llvm::erase_if(result.per_file_success,
                 [&](std::pair<llvm::StringRef, bool> entry) {
                   return entry.first == "." || entry.first == "-" ||
                          entry.first.starts_with("not_file") ||
                          llvm::is_contained(data_->prelude_files, entry.first);
                 });

  if (component_ == "language_server") {
    // The language server doesn't always add a suffix newline, so add one for
    // tests to be happy.
    output_stream << "\n";
  }
  return result;
}

auto ToolchainFileTest::AddArgsForFilename(
    llvm::SmallVectorImpl<std::string>& args, llvm::StringRef filename) const
    -> void {
  if (filename.ends_with(".h")) {
    // C++ header files don't need a corresponding argument.
    return;
  }

  if (filename.ends_with("module.modulemap")) {
    // Convert module map files to clang module map arguments.
    args.push_back("--clang-arg=-fmodule-map-file=" + filename.str());
    return;
  }

  // Anything else is expected to be a .carbon input file.
  args.push_back(filename.str());
}

auto ToolchainFileTest::GetDefaultArgs() const
    -> llvm::SmallVector<std::string> {
  llvm::SmallVector<std::string> args = {"--include-diagnostic-kind"};

  if (component_ == "format") {
    args.insert(args.end(), {"format", "%s"});
    return args;
  } else if (component_ == "language_server") {
    args.insert(args.end(), {"language-server", "--no-prelude-import"});
    return args;
  }

  args.insert(
      args.end(),
      {
          "compile",
          "--phase=" + (component_ == "diagnostics" ? std::string("check")
                                                    : component_.str()),
          // Use the install path to exclude prelude files.
          "--exclude-dump-file-prefix=" +
              PathToString(data_->installation.core_package()),
      });

  if (component_ == "lex") {
    args.insert(args.end(), {"--no-prelude-import", "--dump-tokens",
                             "--omit-file-boundary-tokens"});
  } else if (component_ == "parse") {
    args.insert(args.end(), {"--no-prelude-import", "--dump-parse-tree"});
  } else if (component_ == "check") {
    args.insert(args.end(), {"--dump-sem-ir", "--dump-sem-ir-ranges=only"});
  } else if (component_ == "diagnostics") {
    // Nothing to dump: these tests are only about the rendered diagnostics.
  } else if (component_ == "lower") {
    args.insert(args.end(), {"--dump-llvm-ir", "--target=x86_64-linux-gnu"});
  } else if (component_ == "codegen") {
    args.insert(args.end(), {"--no-include-carbon-core"});
  } else {
    CARBON_FATAL("Unexpected test component {0}: {1}", component_, test_name());
  }

  args.push_back("%s");
  return args;
}

auto ToolchainFileTest::GetDefaultFileRE(
    llvm::ArrayRef<llvm::StringRef> filenames) const -> std::optional<RE2> {
  if (component_ == "lex") {
    return std::make_optional<RE2>(
        llvm::formatv(R"(^- filename: ({0})$)", llvm::join(filenames, "|")));
  }
  return FileTestBase::GetDefaultFileRE(filenames);
}

auto ToolchainFileTest::GetLineNumberReplacements(
    llvm::ArrayRef<llvm::StringRef> filenames) const
    -> llvm::SmallVector<LineNumberReplacement> {
  llvm::SmallVector<LineNumberReplacement> replacements =
      FileTestBase::GetLineNumberReplacements(filenames);

  // Lines that match these regexes can be used to anchor the toolchain output
  // at the line, or in the file split, that is matched by the regex. So these
  // are written carefully to only match output that should get anchored into
  // a file split.
  //
  // The default set of replacements match any filename with a `:` after
  // it. But in frame diagnostics, when we don't have a line number we omit the
  // `:` too. And for diagnostics without a line number, we still want to attach
  // the diagnostic to that file split regardless.
  //
  // Find filenames referenced in diagnostics after the diagnostic line drawing
  // characters (which match `\W` here).
  replacements.push_back({.has_file = true,
                          .re = std::make_shared<RE2>(llvm::formatv(
                              R"(^// CHECK:STDERR: \W+ ({0})(?::(\d+))?$)",
                              llvm::join(filenames, "|"))),
                          .line_formatv = R"({0})"});

  if (component_ == "lex") {
    replacements.push_back({.has_file = false,
                            .re = std::make_shared<RE2>(R"(line: (\s*\d+))"),
                            // The `{{{{` becomes `{{`.
                            .line_formatv = "{{{{ *}}{0}"});
  }
  return replacements;
}

// For Clang AST dump lines, we remove references to builtins because they're
// inconsistent between systems and replace the ids since they're inconsistent
// between runs.
static auto DoClangASTCheckReplacements(std::string& check_line) -> void {
  static constexpr llvm::StringRef ClangDeclIdRegex = "0x[a-f0-9]+";
  static const RE2 is_clang_ast_line_re(
      R"(^// CHECK:STDOUT: (TranslationUnitDecl|[ |]*`?\-))");
  if (!RE2::PartialMatch(check_line, is_clang_ast_line_re)) {
    return;
  }

  // Filter out references to builtins. The `__`-prefixed identifier may be
  // namespace-qualified, such as the AArch64 `std::__va_list`, so a preceding
  // `:` also anchors the match.
  static const RE2 is_builtin_referring_re(
      R"(`-BuiltinType |[ ':]__[a-zA-Z]|\| `\-PointerType 0x[a-f0-9]+ 'char \*'$)");
  if (RE2::PartialMatch(check_line, is_builtin_referring_re)) {
    check_line.clear();
    return;
  }

  // Replace the ids. An id is always preceded by a space, but may be followed
  // by either a space or a closing paren.
  static const RE2 clang_decl_id_re(
      llvm::formatv(" {0}([ )])", ClangDeclIdRegex));
  static const std::string& clang_decl_id_replacement =
      *new std::string(llvm::formatv(" {{{{{0}}}\\1", ClangDeclIdRegex));
  RE2::GlobalReplace(&check_line, clang_decl_id_re, clang_decl_id_replacement);
}

auto ToolchainFileTest::DoExtraCheckReplacements(std::string& check_line) const
    -> void {
  // The path to the core package appears in various places, such as some check
  // diagnostics and debug information produced by lowering, and will differ
  // between testing environments, so don't test it.
  // TODO: Consider adding a content keyword to name the core package, and
  // replace with that instead. Alternatively, consider adding the core
  // package to the VFS with a fixed name.
  absl::StrReplaceAll(
      {{PathToString(data_->installation.core_package()), "{{.*}}"}},
      &check_line);

  if (component_ == "driver") {
    // TODO: Disable token output, it's not interesting for these tests.
    if (llvm::StringRef(check_line).starts_with("// CHECK:STDOUT: {")) {
      check_line = "// CHECK:STDOUT: {{.*}}";
    }
  } else if (component_ == "lex") {
    // Both FileStart and FileEnd regularly have locations on CHECK
    // comment lines that don't work correctly. The line happens to be correct
    // for the FileEnd, but we need to avoid checking the column.
    // The column happens to be right for FileStart, but the line is wrong.
    static RE2 file_token_re(R"((FileEnd.*column: |FileStart.*line: )( *\d+))");
    RE2::Replace(&check_line, file_token_re, R"(\1{{ *\\d+}})");
  } else if (component_ == "check") {
    DoClangASTCheckReplacements(check_line);

    // Reduce instruction numbering sensitivity; this is brittle for
    // instruction edits including adding/removing singleton instructions.
    static RE2 inst_re(
        R"(((?:import_ref [^,]*, |<unexpected>\.)inst)[0-9A-F]+)");
    RE2::GlobalReplace(&check_line, inst_re, R"(\1{{[0-9A-F]+}})");

    // Reduce location sensitivity in imports referring to `Core`; this is
    // brittle for small edits, including comment changes.
    static RE2 core_loc_re(R"((import_ref Core//[^,]*, loc)\d+_\d+)");
    RE2::Replace(&check_line, core_loc_re, R"(\1{{\\d+_\\d+}})");
  } else {
    FileTestBase::DoExtraCheckReplacements(check_line);
  }
}

auto ToolchainFileTest::FinalizeCheckLines(CheckLineArray& check_lines,
                                           bool is_stderr) const -> void {
  if (is_stderr) {
    // A blank row ends each diagnostic. Within one, the rows before the first
    // row with a matched filename, such as a frame's path rows, take that row's
    // location, so that they stay with the frame instead of attaching to
    // whatever came before it. Later rows, until the ending blank row, are all
    // treated as part of the block.
    llvm::SmallVector<FileTestAutoupdater::CheckLine*> unplaced_rows;
    bool block_placed = false;
    for (auto& check_line : check_lines) {
      if (check_line.line() == "// CHECK:STDERR:") {
        unplaced_rows.clear();
        block_placed = false;
      } else if (block_placed) {
        // Trailing rows are placed by the rows before them, even if they
        // contain a filename which would cause them to have a location. We
        // clear the location so that they stay in the current block instead of
        // being placed in the file split they refer to.
        check_line.set_location(0, -1);
      } else if (check_line.line_number() == -1) {
        unplaced_rows.push_back(&check_line);
      } else {
        for (FileTestAutoupdater::CheckLine* row : unplaced_rows) {
          row->set_location(check_line.file_number(), check_line.line_number());
        }
        unplaced_rows.clear();
        block_placed = true;
      }
    }

    // This matches the message's line in the compact form, which starts with
    // its location when it has one, and that location can end with the extent
    // of its range as `-<end>`. No row of a frame matches.
    static const RE2 is_new_diagnostic_re(
        R"(^// CHECK:STDERR: (?:.*:\d*:\d*(?:-\d+)?: )?(?:error|warning): )");
    // If a diagnostic isn't attached to a line, try to position it with its
    // first note.
    FileTestAutoupdater::CheckLine* diagnostic_without_loc = nullptr;
    for (auto& check_line : check_lines) {
      bool has_loc = check_line.line_number() != -1;
      if (RE2::PartialMatch(check_line.line(), is_new_diagnostic_re)) {
        diagnostic_without_loc = has_loc ? nullptr : &check_line;
      } else if (has_loc && diagnostic_without_loc) {
        diagnostic_without_loc->set_location(check_line.file_number(),
                                             check_line.line_number());
        diagnostic_without_loc = nullptr;
      }
    }
  }
}

}  // namespace Carbon::Testing

#endif  // CARBON_TOOLCHAIN_DRIVER_DRIVER_FILE_TEST_BASE_H_
