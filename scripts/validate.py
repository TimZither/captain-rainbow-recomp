#!/usr/bin/env python3
"""Autonomous testing & validation framework for captain-rainbow-recomp.

Stages:
  build     Configure & build toolchain, runtime, and test targets via CMake.
  shaders   Compile GLSL shaders to Vulkan 1.0 SPIR-V & validate via spirv-val.
  warnings  Strict compiler warning gate (-Wall -Wextra -Werror) on all project sources.
  unit      Run C++ PowerPC lifter, runtime, GX, audio, NAND, loader & GPU unit tests.
  gx-diff   Run deterministic GPU vs Software rasterizer differential visual validation.
  e2e       Synthetic mixed-case Wii DATA/ + PPC 750CL DOL -> cr-recomp -> cr-builder -> native execution.
  game      Optional headless cr-player boot, GPU/SW parity, and golden-baseline frame regression (--data).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from validation.ppm_diff import compare_ppm, read_ppm, write_ppm  # noqa: E402
from validation.synthetic_e2e import run_synthetic_e2e  # noqa: E402


ALL_STAGES = ("build", "shaders", "warnings", "unit", "gx-diff", "e2e", "game")


@dataclass
class StageResult:
    name: str
    status: str  # "PASS", "FAIL", "SKIP"
    duration_s: float
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "duration_s": round(self.duration_s, 3),
            "summary": self.summary,
            "details": self.details,
        }


def run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    timeout: int = 300,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )


def find_executable(build_dir: Path, name: str) -> Optional[Path]:
    exe_names = [f"{name}.exe", name] if os.name == "nt" else [name]
    for en in exe_names:
        for p in build_dir.rglob(en):
            if p.is_file() and os.access(p, os.X_OK):
                return p
    return None


def find_shader_tool(tool_name: str) -> Optional[str]:
    found = shutil.which(tool_name)
    if found:
        return found
    local = REPO_ROOT / "build" / "_deps" / "shader-tools" / "root" / "usr" / "bin" / tool_name
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return None


def git_revision() -> str:
    try:
        r = run_cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


# ---------------------------------------------------------------------------
# Stage 1: Configure & Build
# ---------------------------------------------------------------------------
def stage_build(args: argparse.Namespace, build_dir: Path) -> StageResult:
    t0 = time.monotonic()
    details: Dict[str, Any] = {"build_dir": str(build_dir)}

    if not args.skip_configure:
        cmake_cmd = [
            "cmake",
            "-S",
            str(REPO_ROOT),
            "-B",
            str(build_dir),
            f"-DCMAKE_BUILD_TYPE={args.build_type}",
            "-DCR_BUILD_TESTS=ON",
        ]
        if args.sanitizers and os.name != "nt":
            cmake_cmd.extend([
                "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer",
                "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined",
            ])
        if args.generator:
            cmake_cmd.extend(["-G", args.generator])
        cached_sdl = REPO_ROOT / "build" / "_deps" / "sdl3-src"
        if cached_sdl.is_dir() and not os.environ.get("FETCHCONTENT_SOURCE_DIR_SDL3"):
            cmake_cmd.append(f"-DFETCHCONTENT_SOURCE_DIR_SDL3={cached_sdl}")

        r_cfg = run_cmd(cmake_cmd, timeout=300)
        details["configure_rc"] = r_cfg.returncode
        if r_cfg.returncode != 0:
            details["configure_log_tail"] = "\n".join(r_cfg.stdout.splitlines()[-40:])
            return StageResult("build", "FAIL", time.monotonic() - t0, "CMake configure failed", details)

    if not args.skip_build:
        build_cmd = ["cmake", "--build", str(build_dir), "--parallel", str(args.jobs)]
        if os.name == "nt":
            build_cmd.extend(["--config", args.build_type])
        r_bld = run_cmd(build_cmd, timeout=600)
        details["build_rc"] = r_bld.returncode
        if r_bld.returncode != 0:
            details["build_log_tail"] = "\n".join(r_bld.stdout.splitlines()[-40:])
            return StageResult("build", "FAIL", time.monotonic() - t0, "CMake build failed", details)

    summary = "Configured & built all targets"
    if args.skip_configure and args.skip_build:
        summary = "Skipped configure & build (using existing build directory)"
    elif args.skip_configure:
        summary = "Built all targets (reused existing CMake configuration)"
    return StageResult("build", "PASS", time.monotonic() - t0, summary, details)


# ---------------------------------------------------------------------------
# Stage 2: Vulkan SPIR-V Shader Validation
# ---------------------------------------------------------------------------
def stage_shaders(args: argparse.Namespace, work_dir: Path) -> StageResult:
    t0 = time.monotonic()
    glslc = find_shader_tool("glslc")
    glslang = find_shader_tool("glslangValidator")
    spirv_val = find_shader_tool("spirv-val")

    if not glslc and not glslang:
        status = "SKIP" if platform.system() != "Linux" else "FAIL"
        return StageResult(
            "shaders",
            status,
            time.monotonic() - t0,
            "Neither glslc nor glslangValidator found",
            {"glslc": None, "glslangValidator": None, "spirv_val": spirv_val},
        )

    out_dir = work_dir / "shader_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    shader_dir = REPO_ROOT / "runtime" / "cr-runtime" / "shaders"
    vert_src = shader_dir / "gx_tev.vert"
    frag_src = shader_dir / "gx_tev.frag"
    vert_spv = out_dir / "gx_tev.vert.spv"
    frag_spv = out_dir / "gx_tev.frag.spv"

    if glslc:
        cmds = [
            [glslc, "--target-env=vulkan1.0", "-O", "-fshader-stage=vertex", str(vert_src), "-o", str(vert_spv)],
            [glslc, "--target-env=vulkan1.0", "-O", "-fshader-stage=fragment", str(frag_src), "-o", str(frag_spv)],
        ]
        compiler_name = "glslc"
    else:
        assert glslang is not None
        cmds = [
            [glslang, "-V", "--target-env", "vulkan1.0", "-S", "vert", str(vert_src), "-o", str(vert_spv)],
            [glslang, "-V", "--target-env", "vulkan1.0", "-S", "frag", str(frag_src), "-o", str(frag_spv)],
        ]
        compiler_name = "glslangValidator"

    details: Dict[str, Any] = {"compiler": compiler_name, "spirv_val": bool(spirv_val)}
    for cmd in cmds:
        r = run_cmd(cmd, timeout=60)
        if r.returncode != 0:
            details["error"] = r.stdout.strip()
            return StageResult("shaders", "FAIL", time.monotonic() - t0, f"Shader compilation failed ({compiler_name})", details)

    details["vert_spv_bytes"] = vert_spv.stat().st_size
    details["frag_spv_bytes"] = frag_spv.stat().st_size

    if spirv_val:
        for spv in (vert_spv, frag_spv):
            rv = run_cmd([spirv_val, "--target-env", "vulkan1.0", str(spv)], timeout=60)
            if rv.returncode != 0:
                details["spirv_val_error"] = rv.stdout.strip()
                return StageResult("shaders", "FAIL", time.monotonic() - t0, f"spirv-val failed on {spv.name}", details)

    msg = f"Compiled vert ({details['vert_spv_bytes']} B) & frag ({details['frag_spv_bytes']} B) via {compiler_name}"
    if spirv_val:
        msg += " + passed spirv-val (vulkan1.0)"
    return StageResult("shaders", "PASS", time.monotonic() - t0, msg, details)


# ---------------------------------------------------------------------------
# Stage 3: Strict Compiler Warning Gate (-Wall -Wextra -Werror)
# ---------------------------------------------------------------------------
def stage_warnings(args: argparse.Namespace, build_dir: Path) -> StageResult:
    t0 = time.monotonic()
    cc_path = build_dir / "compile_commands.json"
    if not cc_path.is_file():
        return StageResult(
            "warnings",
            "SKIP",
            time.monotonic() - t0,
            f"compile_commands.json not found in {build_dir} (multi-config MSVC generator?)",
            {},
        )

    entries = json.loads(cc_path.read_text(encoding="utf-8"))
    repo_str = str(REPO_ROOT.resolve())
    checked = 0
    failures: List[Dict[str, str]] = []

    for ent in entries:
        src = Path(ent.get("file", "")).resolve()
        src_str = str(src)
        # Only check first-party C++ sources in runtime/, tools/, tests/ (skip FetchContent _deps/)
        if not src_str.startswith(repo_str):
            continue
        rel = src.relative_to(REPO_ROOT.resolve()).as_posix()
        if rel.startswith("build/") or "_deps/" in rel or not rel.endswith((".cpp", ".cc", ".cxx")):
            continue

        if "arguments" in ent and isinstance(ent["arguments"], list):
            tokens = list(ent["arguments"])
        else:
            tokens = shlex.split(ent.get("command", ""), posix=(os.name != "nt"))
        if not tokens:
            continue

        compiler = Path(tokens[0]).name.lower()
        if "cl.exe" in compiler or compiler == "cl":
            # MSVC handled by native CI build; skip GCC/Clang flag translation
            continue

        # Strip -c / -o <obj> and append -fsyntax-only -Wall -Wextra -Werror
        filtered: List[str] = []
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if tok == "-o":
                skip_next = True
                continue
            if tok == "-c":
                continue
            filtered.append(tok)
        filtered.extend(["-fsyntax-only", "-Wall", "-Wextra", "-Werror"])

        r = run_cmd(filtered, cwd=Path(ent.get("directory", str(build_dir))), timeout=120)
        checked += 1
        if r.returncode != 0:
            failures.append({"file": rel, "output": "\n".join(r.stdout.splitlines()[:20])})

    details = {"files_checked": checked, "failure_count": len(failures), "failures": failures}
    if checked == 0:
        return StageResult("warnings", "SKIP", time.monotonic() - t0, "No GCC/Clang C++ compile entries to lint", details)
    if failures:
        return StageResult(
            "warnings",
            "FAIL",
            time.monotonic() - t0,
            f"{len(failures)}/{checked} source file(s) failed -Wall -Wextra -Werror",
            details,
        )
    return StageResult(
        "warnings",
        "PASS",
        time.monotonic() - t0,
        f"All {checked} project C++ source files clean under -Wall -Wextra -Werror",
        details,
    )


# ---------------------------------------------------------------------------
# Stage 4: C++ Unit Tests (ppc_tests)
# ---------------------------------------------------------------------------
def stage_unit(args: argparse.Namespace, build_dir: Path) -> StageResult:
    t0 = time.monotonic()
    cmd = ["ctest", "--test-dir", str(build_dir), "-R", "^ppc_tests$", "--output-on-failure", "--verbose"]
    if os.name == "nt":
        cmd.extend(["-C", args.build_type])
    env = os.environ.copy()
    if args.sanitizers and os.name != "nt":
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    r = run_cmd(cmd, timeout=180, env=env)
    gpu_line = ""
    for line in r.stdout.splitlines():
        if "driver=" in line:
            gpu_line = line.strip()
            break
    details = {"returncode": r.returncode, "gpu_info": gpu_line}
    if r.returncode != 0:
        details["output_tail"] = "\n".join(r.stdout.splitlines()[-40:])
        return StageResult("unit", "FAIL", time.monotonic() - t0, "ppc_tests failed", details)
    msg = "ppc_tests passed" + (f" ({gpu_line})" if gpu_line else "")
    return StageResult("unit", "PASS", time.monotonic() - t0, msg, details)


# ---------------------------------------------------------------------------
# Stage 5: GPU vs Software Differential Visual Validation (gx_diff_tests)
# ---------------------------------------------------------------------------
def stage_gx_diff(args: argparse.Namespace, build_dir: Path, report_dir: Path) -> StageResult:
    t0 = time.monotonic()
    exe = find_executable(build_dir, "gx_diff_tests")
    if not exe:
        return StageResult("gx-diff", "FAIL", time.monotonic() - t0, f"gx_diff_tests binary not found under {build_dir}", {})

    json_path = report_dir / "gx_diff.json"
    cmd = [str(exe), "--json", str(json_path)]
    if args.require_gpu:
        cmd.append("--require-gpu")
    if args.dump_diffs:
        cmd.extend(["--dump-dir", str(report_dir / "gx_diff_ppms")])
    if args.gx_min_psnr is not None:
        cmd.extend(["--min-psnr", str(args.gx_min_psnr)])
    if args.gx_max_mae is not None:
        cmd.extend(["--max-mae", str(args.gx_max_mae)])

    env = os.environ.copy()
    if args.sanitizers and os.name != "nt":
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    r = run_cmd(cmd, timeout=180, env=env)
    details: Dict[str, Any] = {"returncode": r.returncode}
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        details.update(data)
        n_scenes = len(data.get("scenes", []))
        n_fail = int(data.get("failures", 0))
        driver = data.get("gpu_driver", "none")
        if data.get("has_gpu"):
            psnrs = [s["psnr_db"] for s in data.get("scenes", []) if s.get("gpu_compared")]
            min_psnr = min(psnrs) if psnrs else 0.0
            summary = f"{n_scenes - n_fail}/{n_scenes} scenes passed vs GPU (driver={driver}, min PSNR={min_psnr:.2f} dB)"
        else:
            summary = f"{n_scenes - n_fail}/{n_scenes} scenes passed software sanity (no GPU available)"
    else:
        details["output_tail"] = "\n".join(r.stdout.splitlines()[-30:])
        summary = "gx_diff_tests did not emit JSON report"

    return StageResult("gx-diff", "PASS" if r.returncode == 0 else "FAIL", time.monotonic() - t0, summary, details)


# ---------------------------------------------------------------------------
# Stage 6: Synthetic End-to-End Pipeline Validation
# ---------------------------------------------------------------------------
def stage_e2e(args: argparse.Namespace, build_dir: Path, work_dir: Path) -> StageResult:
    t0 = time.monotonic()
    cr_recomp = find_executable(build_dir, "cr-recomp")
    cr_builder = find_executable(build_dir, "cr-builder")
    if not cr_recomp or not cr_builder:
        return StageResult(
            "e2e",
            "FAIL",
            time.monotonic() - t0,
            f"Missing binaries (cr-recomp={cr_recomp}, cr-builder={cr_builder})",
            {},
        )
    res = run_synthetic_e2e(
        repo_root=REPO_ROOT,
        build_dir=build_dir,
        work_dir=work_dir / "synthetic_e2e",
        cr_recomp=cr_recomp,
        cr_builder=cr_builder,
    )
    return StageResult("e2e", "PASS" if res.passed else "FAIL", time.monotonic() - t0, res.summary, res.details)


# ---------------------------------------------------------------------------
# Stage 7: Optional Real-Game Headless Boot & Frame Regression
# ---------------------------------------------------------------------------
def stage_game(args: argparse.Namespace, build_dir: Path, work_dir: Path, report_dir: Path) -> StageResult:
    t0 = time.monotonic()
    if not args.data:
        return StageResult("game", "SKIP", time.monotonic() - t0, "No --data <DATA> provided; real-game stage skipped", {})

    data_dir = Path(args.data).resolve()
    if not data_dir.is_dir():
        return StageResult("game", "FAIL", time.monotonic() - t0, f"--data path does not exist: {data_dir}", {})

    player_exe: Optional[Path] = Path(args.player).resolve() if args.player else None
    if player_exe is None:
        player_exe = find_executable(build_dir, "cr-player")

    if player_exe is None and args.build_player:
        cr_builder = find_executable(build_dir, "cr-builder")
        cr_recomp = find_executable(build_dir, "cr-recomp")
        if not cr_builder or not cr_recomp:
            return StageResult("game", "FAIL", time.monotonic() - t0, "Cannot build cr-player: cr-builder/cr-recomp missing", {})
        game_out = work_dir / "game_player_out"
        bcmd = [
            str(cr_builder),
            "--data",
            str(data_dir),
            "--out",
            str(game_out),
            "--recomp",
            str(cr_recomp),
            "--source",
            str(REPO_ROOT),
            "--jobs",
            str(args.jobs),
        ]
        print(f"[validate]   building cr-player via cr-builder (out={game_out}, jobs={args.jobs})...", flush=True)
        rb = run_cmd(bcmd, timeout=1800)
        if rb.returncode != 0:
            return StageResult(
                "game",
                "FAIL",
                time.monotonic() - t0,
                "cr-builder failed while building cr-player",
                {"log_tail": "\n".join(rb.stdout.splitlines()[-40:])},
            )
        player_exe = find_executable(game_out / "dist", "cr-player") or find_executable(game_out, "cr-player")

    if player_exe is None or not player_exe.is_file():
        return StageResult(
            "game",
            "FAIL",
            time.monotonic() - t0,
            "cr-player executable not found (pass --player <path> or --build-player)",
            {},
        )

    frames = sorted({int(x.strip()) for x in args.game_frames.split(",") if x.strip()})
    if not frames:
        return StageResult("game", "SKIP", time.monotonic() - t0, "No game frames specified", {})

    dumps_dir = report_dir / "game_frames"
    dumps_dir.mkdir(parents=True, exist_ok=True)
    save_dir = work_dir / "game_saves"
    save_dir.mkdir(parents=True, exist_ok=True)

    baseline_dir = Path(args.baselines).resolve() if args.baselines else None
    update_dir = Path(args.update_baselines).resolve() if args.update_baselines else None
    manifest: Dict[str, Any] = {}
    if update_dir:
        update_dir.mkdir(parents=True, exist_ok=True)

    frames_csv = ",".join(str(f) for f in frames)
    max_frame = max(frames)

    def run_player_batch(mode: str) -> Tuple[bool, str]:
        for fnum in frames:
            stale = dumps_dir / f"frame_{fnum:05d}_{mode}.ppm"
            if stale.exists():
                stale.unlink()
        mode_save = save_dir / mode
        if mode_save.exists():
            shutil.rmtree(mode_save)
        cmd = [
            str(player_exe),
            "--data",
            str(data_dir),
            "--save-dir",
            str(mode_save),
            "--headless",
            "--scale",
            str(args.game_scale),
            "--max-frames",
            str(max_frame),
            "--dump-frames",
            frames_csv,
            "--dump-dir",
            str(dumps_dir),
            "--dump-suffix",
            f"_{mode}.ppm",
        ]
        if mode == "sw":
            cmd.append("--software")
        if args.auto_press_a:
            cmd.append("--auto-press-a")
        r = run_cmd(cmd, timeout=args.game_timeout)
        if r.returncode != 0:
            return False, "\n".join(r.stdout.splitlines()[-20:])
        return True, ""

    print(
        f"[validate]   running single-pass GPU & SW headless cr-player for frames [{frames_csv}] (max={max_frame})...",
        flush=True,
    )
    gpu_run_ok, gpu_run_err = run_player_batch("gpu")
    sw_run_ok, sw_run_err = run_player_batch("sw")

    frame_reports: List[Dict[str, Any]] = []
    failures = 0

    for fnum in frames:
        frec: Dict[str, Any] = {"frame": fnum, "passed": True}
        gpu_ppm_path = dumps_dir / f"frame_{fnum:05d}_gpu.ppm"
        sw_ppm_path = dumps_dir / f"frame_{fnum:05d}_sw.ppm"

        gpu_ok = gpu_run_ok and gpu_ppm_path.is_file()
        sw_ok = sw_run_ok and sw_ppm_path.is_file()
        gpu_err = gpu_run_err if not gpu_run_ok else ("" if gpu_ok else f"Missing {gpu_ppm_path.name}")
        sw_err = sw_run_err if not sw_run_ok else ("" if sw_ok else f"Missing {sw_ppm_path.name}")
        frec["gpu_ok"] = gpu_ok
        frec["sw_ok"] = sw_ok
        if not gpu_ok:
            frec["gpu_error"] = gpu_err
            frec["passed"] = False
        if not sw_ok:
            frec["sw_error"] = sw_err
            frec["passed"] = False

        if gpu_ok and sw_ok:
            img_gpu = read_ppm(gpu_ppm_path)
            img_sw = read_ppm(sw_ppm_path)
            frec["gpu_stats"] = img_gpu.stats()
            frec["sw_stats"] = img_sw.stats()
            diff_out = dumps_dir / f"frame_{fnum:05d}_gpu_vs_sw_diff.ppm"
            dm = compare_ppm(img_sw, img_gpu, pixel_tol=6, diff_out=diff_out)
            frec["gpu_vs_sw"] = dm.to_dict()
            if dm.psnr_db < args.min_psnr or dm.mae > args.max_mae:
                frec["passed"] = False
                frec["note"] = f"GPU vs SW diff exceeded threshold (PSNR={dm.psnr_db:.2f} dB, MAE={dm.mae:.2f})"

            if update_dir:
                gold_path = update_dir / f"frame_{fnum:05d}.ppm"
                write_ppm(gold_path, img_gpu)
                manifest[str(fnum)] = {
                    "file": gold_path.name,
                    "sha256": img_gpu.sha256(),
                    "width": img_gpu.width,
                    "height": img_gpu.height,
                    "stats": frec["gpu_stats"],
                }

            if baseline_dir:
                gold_path = baseline_dir / f"frame_{fnum:05d}.ppm"
                if not gold_path.is_file():
                    frec["baseline_status"] = "MISSING"
                    frec["passed"] = False
                else:
                    gold_img = read_ppm(gold_path)
                    bdiff_path = dumps_dir / f"frame_{fnum:05d}_baseline_diff.ppm"
                    bm = compare_ppm(gold_img, img_gpu, pixel_tol=4, diff_out=bdiff_path)
                    frec["baseline_diff"] = bm.to_dict()
                    if bm.psnr_db < args.min_psnr or bm.mae > args.max_mae:
                        frec["baseline_status"] = "REGRESSION"
                        frec["passed"] = False
                    else:
                        frec["baseline_status"] = "OK"

        if not frec["passed"]:
            failures += 1
        gvs = frec.get("gpu_vs_sw", {})
        print(
            f"[validate]   frame {fnum}: [{'PASS' if frec['passed'] else 'FAIL'}] "
            f"gpu_ok={gpu_ok} sw_ok={sw_ok} "
            f"PSNR={gvs.get('psnr_db', 0.0):.2f} dB MAE={gvs.get('mae', 0.0):.2f} "
            f"non_black={frec.get('gpu_stats', {}).get('non_black_pct', 0.0):.1f}%",
            flush=True,
        )
        frame_reports.append(frec)

    if update_dir and manifest:
        (update_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "git_rev": git_revision(),
                    "scale": args.game_scale,
                    "frames": manifest,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    details = {"player": str(player_exe), "frames": frame_reports, "failures": failures}
    summary = f"Validated {len(frames) - failures}/{len(frames)} real-game headless frames"
    return StageResult("game", "PASS" if failures == 0 else "FAIL", time.monotonic() - t0, summary, details)


# ---------------------------------------------------------------------------
# Report Generation (JSON + Markdown)
# ---------------------------------------------------------------------------
def write_reports(report_dir: Path, results: List[StageResult], total_s: float) -> Tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    overall_pass = all(r.status in ("PASS", "SKIP") for r in results)
    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_rev": git_revision(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "overall": "PASS" if overall_pass else "FAIL",
        "total_duration_s": round(total_s, 3),
        "stages": [r.to_dict() for r in results],
    }

    json_path = report_dir / "report.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md: List[str] = [
        f"# Captain Rainbow Validation Report (`{payload['overall']}`)",
        "",
        f"- **Timestamp (UTC):** {payload['timestamp_utc']}",
        f"- **Commit:** `{payload['git_rev']}`",
        f"- **Platform:** `{payload['platform']}`",
        f"- **Total Duration:** `{payload['total_duration_s']:.2f}s`",
        "",
        "## Stage Summary",
        "",
        "| Stage | Status | Time (s) | Summary |",
        "|---|---|---:|---|",
    ]
    for r in results:
        md.append(f"| `{r.name}` | **{r.status}** | {r.duration_s:.2f} | {r.summary} |")

    # Append GX GPU-vs-SW differential table if present
    gx_res = next((r for r in results if r.name == "gx-diff"), None)
    if gx_res and gx_res.details.get("scenes"):
        md.extend(
            [
                "",
                f"## GX Differential Validation (`driver={gx_res.details.get('gpu_driver', 'none')}`)",
                "",
                "| Scene | Result | PSNR (dB) | MAE | Max Diff | Mismatch % | SW (ms) | GPU (ms) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sc in gx_res.details["scenes"]:
            st = "PASS" if sc["passed"] else "FAIL"
            md.append(
                f"| `{sc['name']}` | **{st}** | {sc['psnr_db']:.2f} | {sc['mae']:.2f} | "
                f"{sc['max_diff']} | {sc['mismatch_pct']:.2f}% | {sc['sw_ms']:.2f} | {sc['gpu_ms']:.2f} |"
            )

    # Append real-game headless regression table if present
    game_res = next((r for r in results if r.name == "game"), None)
    if game_res and game_res.details.get("frames"):
        md.extend(
            [
                "",
                "## Real-Game Headless Validation (`cr-player`)",
                "",
                "| Frame | Result | GPU OK | SW OK | GPU vs SW PSNR (dB) | MAE | Max Diff | Non-Black % | Baseline |",
                "|---:|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        for fr in game_res.details["frames"]:
            st = "PASS" if fr.get("passed") else "FAIL"
            gvs = fr.get("gpu_vs_sw", {})
            nb = fr.get("gpu_stats", {}).get("non_black_pct", 0.0)
            bstat = fr.get("baseline_status", "—")
            md.append(
                f"| `{fr['frame']}` | **{st}** | {fr.get('gpu_ok')} | {fr.get('sw_ok')} | "
                f"{gvs.get('psnr_db', 0.0):.2f} | {gvs.get('mae', 0.0):.2f} | {gvs.get('max_diff', 0)} | "
                f"{nb:.1f}% | {bstat} |"
            )

    # Append failure details if any
    failed = [r for r in results if r.status == "FAIL"]
    if failed:
        md.extend(["", "## Failure Diagnostics"])
        for r in failed:
            md.append(f"\n### Stage `{r.name}`")
            md.append(f"```json\n{json.dumps(r.details, indent=2)[:4000]}\n```")

    md_path = report_dir / "report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return json_path, md_path


def snapshot_source_mtimes() -> Dict[str, float]:
    mtimes: Dict[str, float] = {}
    watch_dirs = ("runtime", "tools", "tests", "scripts")
    for wd in watch_dirs:
        root = REPO_ROOT / wd
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".cpp", ".hpp", ".h", ".c", ".vert", ".frag", ".cmake", ".py", ".txt"):
                try:
                    mtimes[str(p)] = p.stat().st_mtime
                except OSError:
                    pass
    for top in ("CMakeLists.txt", "CMakePresets.json"):
        p = REPO_ROOT / top
        if p.is_file():
            mtimes[str(p)] = p.stat().st_mtime
    return mtimes


def run_once(args: argparse.Namespace) -> int:
    t_all = time.monotonic()
    build_dir = Path(args.build_dir).resolve()
    report_dir = Path(args.report_dir).resolve() if args.report_dir else (build_dir / "validation-report")
    work_dir = build_dir / "validation-work"
    work_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    if args.stages == "all":
        selected = list(ALL_STAGES)
    else:
        selected = [s.strip() for s in args.stages.split(",") if s.strip()]
        invalid = [s for s in selected if s not in ALL_STAGES]
        if invalid:
            print(f"[validate] Unknown stage(s): {', '.join(invalid)}. Valid: {', '.join(ALL_STAGES)}", file=sys.stderr)
            return 2

    results: List[StageResult] = []
    build_failed = False

    for st in selected:
        if build_failed and st in ("warnings", "unit", "gx-diff", "e2e", "game"):
            results.append(StageResult(st, "SKIP", 0.0, "Skipped because build stage failed", {}))
            continue

        print(f"[validate] === Stage: {st} ===", flush=True)
        if st == "build":
            res = stage_build(args, build_dir)
            if res.status == "FAIL":
                build_failed = True
        elif st == "shaders":
            res = stage_shaders(args, work_dir)
        elif st == "warnings":
            res = stage_warnings(args, build_dir)
        elif st == "unit":
            res = stage_unit(args, build_dir)
        elif st == "gx-diff":
            res = stage_gx_diff(args, build_dir, report_dir)
        elif st == "e2e":
            res = stage_e2e(args, build_dir, work_dir)
        elif st == "game":
            res = stage_game(args, build_dir, work_dir, report_dir)
        else:
            continue

        print(f"[validate] [{res.status}] {res.name} ({res.duration_s:.2f}s): {res.summary}", flush=True)
        results.append(res)

    total_s = time.monotonic() - t_all
    json_path, md_path = write_reports(report_dir, results, total_s)
    overall_ok = all(r.status in ("PASS", "SKIP") for r in results)

    print("", flush=True)
    print(f"[validate] OVERALL: {'PASS' if overall_ok else 'FAIL'} in {total_s:.2f}s", flush=True)
    print(f"[validate] Reports: {md_path} | {json_path}", flush=True)
    return 0 if overall_ok else 1


def parse_args() -> argparse.Namespace:
    default_build = Path(tempfile.gettempdir()) / "cr-validate-build"
    p = argparse.ArgumentParser(description="Autonomous testing & validation framework for captain-rainbow-recomp")
    p.add_argument("--build-dir", default=str(default_build), help="CMake build directory (default: <tmp>/cr-validate-build)")
    p.add_argument("--report-dir", default=None, help="Directory for report.json, report.md, and diff PPMs")
    p.add_argument("--stages", default="all", help="Comma-separated stages or 'all': " + ",".join(ALL_STAGES))
    p.add_argument("--build-type", default="Release", help="CMake build type (default: Release)")
    p.add_argument("--sanitizers", action="store_true", help="Enable ASan+UBSan on C++ targets (GCC/Clang)")
    p.add_argument("--generator", default=None, help="Optional CMake generator override (e.g. Ninja)")
    p.add_argument("--jobs", type=int, default=min(os.cpu_count() or 4, 8), help="Parallel build jobs")
    p.add_argument("--skip-configure", action="store_true", help="Reuse existing CMakeCache in --build-dir")
    p.add_argument("--skip-build", action="store_true", help="Skip building targets (assumes already built)")
    p.add_argument("--require-gpu", action="store_true", help="Fail gx-diff if no hardware GPU is available")
    p.add_argument("--dump-diffs", action="store_true", help="Dump SW, GPU, and 10x amplified diff PPMs for gx-diff scenes")
    p.add_argument("--gx-min-psnr", type=float, default=None, help="Override minimum PSNR (dB) for gx-diff scenes")
    p.add_argument("--gx-max-mae", type=float, default=None, help="Override maximum MAE for gx-diff scenes")
    # Optional real-game headless regression stage
    p.add_argument("--data", default=None, help="Path to user-extracted Wii DATA/ directory to run headless game regression")
    p.add_argument("--player", default=None, help="Path to prebuilt cr-player executable")
    p.add_argument("--build-player", action="store_true", help="Build cr-player via cr-builder when --data is provided")
    p.add_argument("--game-frames", default="30,120", help="Comma-separated frame numbers to dump & verify (default: 30,120)")
    p.add_argument("--game-scale", type=int, default=1, help="Render scale (1..4) for headless game validation")
    p.add_argument("--game-timeout", type=int, default=180, help="Per-frame cr-player timeout in seconds")
    p.add_argument("--auto-press-a", action="store_true", help="Pass --auto-press-a to cr-player")
    p.add_argument("--baselines", default=None, help="Directory of golden baseline PPMs for game frame regression")
    p.add_argument("--update-baselines", default=None, help="Write dumped game frames as golden baselines into this directory")
    p.add_argument("--min-psnr", type=float, default=30.0, help="Minimum PSNR (dB) for game parity & baseline checks")
    p.add_argument("--max-mae", type=float, default=5.0, help="Maximum MAE for game parity & baseline checks")
    p.add_argument("--watch", nargs="?", const=2.0, type=float, default=None, help="Continuously re-run validation on file changes (poll interval seconds)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.watch is None:
        return run_once(args)

    print(f"[validate] Entering autonomous watch mode (poll every {args.watch:.1f}s; Ctrl-C to stop)...", flush=True)
    last_snap = snapshot_source_mtimes()
    run_once(args)
    try:
        while True:
            time.sleep(max(0.5, args.watch))
            cur_snap = snapshot_source_mtimes()
            if cur_snap != last_snap:
                changed = sorted(set(cur_snap) ^ set(last_snap)) + sorted(
                    k for k in set(cur_snap) & set(last_snap) if cur_snap[k] != last_snap[k]
                )
                print(f"\n[validate] Detected {len(changed)} file change(s): {', '.join(Path(c).name for c in changed[:5])}", flush=True)
                last_snap = cur_snap
                run_once(args)
    except KeyboardInterrupt:
        print("\n[validate] Watch mode stopped.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
