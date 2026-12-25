from __future__ import annotations

import argparse
import copy
import io
import math
import os
import re
import tempfile
from pathlib import Path


class SimpleDiGraph:
    """Tiny directed graph subset used by waveform tracing."""

    def __init__(self):
        self.nodes = {}
        self._succ = {}
        self._pred = {}
        self._edge_attrs = {}

    def __contains__(self, node):
        return node in self.nodes

    def __getitem__(self, source):
        return {
            target: self._edge_attrs[(source, target)]
            for target in self._succ.get(source, set())
        }

    def add_node(self, node, **attrs):
        self.nodes.setdefault(node, {})
        self.nodes[node].update(attrs)
        self._succ.setdefault(node, set())
        self._pred.setdefault(node, set())

    def add_edge(self, source, target, **attrs):
        self.add_node(source)
        self.add_node(target)
        self._succ[source].add(target)
        self._pred[target].add(source)
        self._edge_attrs[(source, target)] = attrs

    def has_edge(self, source, target):
        return (source, target) in self._edge_attrs

    def predecessors(self, node):
        return iter(self._pred.get(node, set()))



# Benchmarks whose testbenches follow the RTLLM_V2_WAVE layout
# (<design>_tb, dut / ref_model instances, <port>_ref / <port>_dut).
RTLLM2_STYLE = {"RTLLM2", "VDB_DEV", "VDB_BUILD"}

def _toplogic_tree_traverse(
    self,
    network_G: SimpleDiGraph,
    rvalue: bool = False,
    lvalue: bool = False,
    offset: int = 0,
):
    """Build a signal/control dependency graph from a PyVerilog AST node.

    This method is copied into this standalone file because VerilogCoder uses
    a patched PyVerilog AST class. Installing upstream PyVerilog alone does not
    provide ``toplogic_tree_traverse``.
    """

    indent = 2
    rnodes = []
    lnodes = []
    cnodes = []
    attrlist = {}
    if self.attr_names:
        attrlist = {n: getattr(self, n) for n in self.attr_names}

    if hasattr(self, "end_lineno"):
        lines = (self.lineno, self.end_lineno)
    else:
        lines = (self.lineno, self.lineno)

    if self.__class__.__name__ == "Rvalue":
        rvalue = True
    if self.__class__.__name__ == "Lvalue":
        lvalue = True

    for child in self.children():
        child_nodes, child_rnodes, child_lnodes = child.toplogic_tree_traverse(
            network_G, rvalue, lvalue, offset + indent
        )
        cnodes.extend(child_nodes)
        rnodes.extend(child_rnodes)
        lnodes.extend(child_lnodes)

    if self.__class__.__name__ in ["AlwaysComb", "Always", "Assign", "ModuleDef"]:
        if self.__class__.__name__ == "ModuleDef":
            control_name = self.__class__.__name__ + "_" + attrlist["name"]
        else:
            control_name = (
                self.__class__.__name__ + "_lines_" + str(lines[0]) + "_" + str(lines[1])
            )
        if control_name not in network_G:
            network_G.add_node(control_name, line=lines)
        for child_name in cnodes:
            network_G.add_edge(
                control_name, child_name, lines=lines, type=self.__class__.__name__
            )
        cnodes = [control_name]
    elif "name" in attrlist and attrlist["name"] != "":
        if attrlist["name"] not in network_G:
            network_G.add_node(attrlist["name"], lines=lines, type=self.__class__.__name__)
        cnodes.append(attrlist["name"])
        if rvalue:
            rnodes.append(attrlist["name"])
        elif lvalue:
            lnodes.append(attrlist["name"])
    elif self.__class__.__name__ == "IntConst" and rvalue:
        int_const_name = self.__class__.__name__ + "_" + attrlist["value"]
        if attrlist["value"] not in network_G:
            network_G.add_node(int_const_name, lines=lines)
        rnodes.append(int_const_name)

    if (not rvalue and not lvalue) and (len(rnodes) > 0 and len(lnodes) > 0):
        for child_name in rnodes:
            if child_name == lnodes[-1]:
                continue
            network_G.add_edge(child_name, lnodes[-1], lines=lines, type=self.__class__.__name__)
        rnodes = []
        lnodes = []

    if self.__class__.__name__ in ["CaseStatement", "IfStatement"]:
        for idx in range(1, len(cnodes)):
            network_G.add_edge(cnodes[0], cnodes[idx], lines=lines, type=self.__class__.__name__)

    return cnodes, copy.deepcopy(rnodes), copy.deepcopy(lnodes)


def binary_string_to_hex(value: str) -> str:
    """Small local replacement for vcdvcd.binary_string_to_hex."""

    value = str(value).strip()
    if value == "" or any(ch.lower() in value for ch in ("x", "z", "-")):
        return "x"
    return format(int(value, 2), "x")


def _rtllm2_table_value_to_hex(value) -> str:
    value = str(value).strip()
    if value == "" or value == "-999" or value.lower() == "nan":
        return "x"
    if not re.fullmatch(r"[01]+", value):
        return "x"
    return binary_string_to_hex(value)


def _rtllm2_map_dataframe(df, func):
    if hasattr(df, "map"):
        return df.map(func)
    return df.applymap(func)


def _pyverilog_compat_source(source: str) -> str:
    """Downgrade a small SV subset that Verilator accepts but PyVerilog rejects."""

    function_header = re.compile(
        r"^(\s*function\s+(?:automatic\s+)?(?:signed\s+)?(?:\[[^\]]+\]\s+)?)([A-Za-z_]\w*)\s*\(([^;]*)\)\s*;\s*$"
    )
    port_decl = re.compile(
        r"^(input|output|inout)\s+((?:(?:wire|reg|logic|signed)\s+)*(?:\[[^\]]+\]\s+)?)?([A-Za-z_]\w*)$"
    )
    converted = []
    for line in source.splitlines():
        match = function_header.match(line)
        if not match:
            converted.append(line)
            continue

        prefix, name, ports = match.groups()
        declarations = []
        ok = True
        for raw_port in ports.split(","):
            raw_port = raw_port.strip()
            port_match = port_decl.match(raw_port)
            if not port_match:
                ok = False
                break
            direction, decl_type, port_name = port_match.groups()
            declarations.append(f"{line[:len(line) - len(line.lstrip())]}  {direction} {(decl_type or '').strip()} {port_name};".replace("  ;", ";"))
        if not ok:
            converted.append(line)
            continue

        converted.append(f"{prefix}{name};")
        converted.extend(declarations)
    return _strip_pyverilog_block_local_decls("\n".join(converted) + ("\n" if source.endswith("\n") else ""))


def _strip_pyverilog_block_local_decls(source: str) -> str:
    """Remove procedural block-local declarations unsupported by older PyVerilog."""

    local_decl = re.compile(
        r"^(?P<indent>\s*)(?P<kind>reg|logic|integer)\b(?P<body>[^;]*);\s*(?P<comment>//.*)?$"
    )
    in_function = False
    procedural_depth = 0
    stripped = []

    for line in source.splitlines():
        stripped_line = line.strip()
        if re.match(r"^function\b", stripped_line):
            in_function = True
        if re.match(r"^endfunction\b", stripped_line):
            in_function = False

        starts_procedural = bool(re.search(r"\b(always|initial)\b", line))
        if starts_procedural and not in_function:
            procedural_depth = max(procedural_depth, 1)

        match = local_decl.match(line)
        if procedural_depth > 0 and not in_function and match:
            indent = match.group("indent")
            body = match.group("body").strip()
            comment = match.group("comment") or ""
            init_match = re.match(
                r"(?:signed\s+)?(?:\[[^\]]+\]\s+)?(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<expr>.+)$",
                body,
            )
            if init_match:
                stripped.append(f"{indent}{init_match.group('name')} = {init_match.group('expr')}; {comment}".rstrip())
            else:
                stripped.append(f"{indent}// pyverilog-compat removed block-local declaration: {stripped_line}")
        else:
            stripped.append(line)

        if procedural_depth > 0 and not in_function:
            begin_count = len(re.findall(r"\bbegin\b", line))
            end_count = len(re.findall(r"\bend\b", line))
            if starts_procedural and begin_count == 0:
                procedural_depth = 0
            else:
                procedural_depth += begin_count - end_count
                procedural_depth = max(procedural_depth, 0)

    return "\n".join(stripped) + ("\n" if source.endswith("\n") else "")


def _prepare_pyverilog_filelist(filelist: list[str]) -> tuple[list[str], tempfile.TemporaryDirectory | None]:
    compat_sources = []
    changed = False
    for verilog_file in filelist:
        with open(verilog_file, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()
        compat = _pyverilog_compat_source(source)
        compat_sources.append((verilog_file, compat))
        changed = changed or compat != source

    if not changed:
        return filelist, None

    temp_root = Path.cwd() / "temp"
    temp_root.mkdir(exist_ok=True)
    temp_dir = tempfile.TemporaryDirectory(prefix="pyverilog_compat_", dir=str(temp_root))
    compat_filelist = []
    for original_path, compat in compat_sources:
        compat_path = Path(temp_dir.name) / Path(original_path).name
        with open(compat_path, "w", encoding="utf-8") as f:
            f.write(compat)
        compat_filelist.append(str(compat_path))
    return compat_filelist, temp_dir


def _generate_top_logic_graph(filelist: list[str]) -> SimpleDiGraph:
    from pyverilog.vparser.ast import Node as PyverilogNode
    from pyverilog.vparser.parser import parse

    # Make this file independent of VerilogCoder's patched PyVerilog copy.
    PyverilogNode.toplogic_tree_traverse = _toplogic_tree_traverse

    for verilog_file in filelist:
        if not os.path.exists(verilog_file):
            raise OSError("file not found: " + verilog_file)

    compat_filelist, compat_temp_dir = _prepare_pyverilog_filelist(filelist)
    try:
        ast, _directives = parse(compat_filelist, preprocess_include=[], preprocess_define=[])
        graph = SimpleDiGraph()
        ast.toplogic_tree_traverse(network_G=graph, rvalue=False, lvalue=False)
        return graph
    finally:
        if compat_temp_dir is not None:
            compat_temp_dir.cleanup()


class DebugGraph:
    """AST dependency graph used to backtrace control signals."""

    def __init__(self, verilog_filelist: list[str]):
        self.filelist = verilog_filelist
        self.parse_error = None
        try:
            self.graph = _generate_top_logic_graph(verilog_filelist)
        except Exception as exc:
            self.parse_error = exc
            print(f"[Warning] PyVerilog graph parse failed; falling back to port-only trace: {exc}")
            self.graph = SimpleDiGraph()

    def get_k_control_signals(
        self, target_signals: list[str], k: int, signal_only: bool = False
    ):
        control_signals = {}
        signal_level_tracer = []
        q = []

        for signal in target_signals:
            q.append((signal, signal))
            if signal not in self.graph.nodes:
                self.graph.add_node(signal, lines=(0, 0))
            control_signals[signal] = self.graph.nodes[signal].get("lines", (0, 0))

        for _level in range(k + 1):
            tmp_q = []
            level_signal_control_rels = []
            while len(q) > 0:
                cur_signal = q.pop(0)
                level_signal_control_rels.append(cur_signal[0] + "->" + cur_signal[1])
                if cur_signal[0] not in control_signals:
                    if self.graph.has_edge(cur_signal[0], cur_signal[1]):
                        control_signals[cur_signal[0]] = self.graph[cur_signal[0]][
                            cur_signal[1]
                        ]["lines"]
                    else:
                        print("[Error] Edge not found! - ", cur_signal)

                controls = self.graph.predecessors(cur_signal[0])
                for control in controls:
                    if control in control_signals:
                        continue
                    if (
                        "type" in self.graph.nodes[control]
                        and self.graph.nodes[control]["type"] in ["Parameter", "Localparam"]
                    ):
                        continue
                    if signal_only and (
                        re.match("^Always", control)
                        or re.match("^Assign", control)
                        or re.match("^Module", control)
                        or re.match("^IntConst", control)
                    ):
                        continue
                    tmp_q.append((control, cur_signal[0]))

            print(tmp_q)
            q = copy.deepcopy(tmp_q)
            signal_level_tracer.append(level_signal_control_rels)

        return control_signals, signal_level_tracer


def get_raw_signal_name(name: str) -> str:
    if "_dut" in name:
        match = re.search("_dut", name)
        return name[: match.start()]
    if "_ref" in name:
        match = re.search("_ref", name)
        return name[: match.start()]
    if "_tb" in name:
        match = re.search("_tb", name)
        return name[: match.start()]
    return name


def tabular_via_callback(
    vcd_path,
    offset: int,
    mismatch_columns: list[str],
    window_size: int = 10,
    ori_mismatch_columns: list[str] | None = None,
):
    from vcdvcd import VCDVCD, StreamParserCallbacks

    class CustomCallback(StreamParserCallbacks):
        def __init__(self, printIds=None, lines=20, offset=0):
            self._printIdx = printIds or {}
            self._references_to_widths = {}
            self.lines = lines
            self.counter = 0
            self.offset = offset

        def enddefinitions(self, vcd, signals, cur_sig_vals):
            vcd.io = io.StringIO()
            self._printIdx = (
                self._printIdx
                if self._printIdx
                else {i: i.split(".")[-1] for i in vcd.signals}
            )

            if signals:
                self._print_dumps_refs = signals
            else:
                self._print_dumps_refs = sorted(
                    vcd.data[i].references[0] for i in cur_sig_vals.keys()
                )

            for i, ref in enumerate(self._print_dumps_refs, 1):
                identifier_code = vcd.references_to_ids[ref]
                size = int(vcd.data[identifier_code].size)
                width = max((size // 4), int(math.floor(math.log10(i))) + 1)
                self._references_to_widths[ref] = width

            to_print = "// {0:<16}".format("time")
            for ref in vcd.signals:
                string = "{0:>{1}s}".format(
                    self._printIdx[ref], self._references_to_widths.get(ref, 1)
                )
                to_print += "{0:<16}".format(string)
            print(to_print, file=vcd.io)

        def time(self, vcd, time, cur_sig_vals):
            self.counter += 1
            if self.counter > self.offset + self.lines or self.counter < self.offset:
                return

            if vcd.signal_changed:
                ss = ["// {0:<16}".format(str(time) + "ns")]
                for ref in self._printIdx:
                    identifier_code = vcd.references_to_ids[ref]
                    value = cur_sig_vals[identifier_code]
                    string = "{0:>{1}s}".format(
                        binary_string_to_hex(value), self._references_to_widths.get(ref, 1)
                    )
                    ss.append("{0:<16}".format(string))
                print("".join(ss), file=vcd.io)

    vcd = VCDVCD(
        vcd_path,
        callbacks=CustomCallback(offset=offset, lines=window_size),
        store_tvs=False,
        only_sigs=False,
    )
    return vcd.io.getvalue()


def _insert_field_before_bracket(string: str, field: str) -> str:
    index = string.find("[")
    if index != -1:
        return string[:index] + field + string[index:]
    return string + field


def _is_realbench(benchmark: str) -> bool:
    return benchmark == "realbench_module"


def tabular_via_dataframe(
    benchmark,
    design,
    vcd_path,
    offset: int,
    mismatch_columns: list[str],
    window_size: int = 5,
    ori_mismatch_columns: list[str] | None = None,
):
    import numpy as np
    import pandas as pd
    from vcdvcd import VCDVCD

    ori_mismatch_columns = ori_mismatch_columns or []
    vcd = VCDVCD(vcd_path)
    n_row = vcd.endtime + 1
    n_col = len(vcd.signals)
    matrix_dtype = object if benchmark in RTLLM2_STYLE else float
    matrix = np.full((n_row, n_col), np.nan, dtype=matrix_dtype)
    for e, ref in enumerate(vcd.signals):
        symbol = vcd.references_to_ids[ref]
        for ts, signal in vcd.data[symbol].tv:
            try:
                if benchmark in RTLLM2_STYLE:
                    signal = str(signal).strip()
                    matrix[ts, e] = signal if re.fullmatch(r"[01]+", signal) else "-999"
                else:
                    matrix[ts, e] = int(signal) if signal.isdigit() else -999
            except Exception:
                matrix[ts, e] = "-999" if benchmark in RTLLM2_STYLE else -999

    transformed_signals = []
    if benchmark == 'verilogEval':
        for signal in vcd.signals:
            signal_fields = signal.split(".")
            if signal_fields[-1] == "clk":
                transformed_signals.append(signal_fields[-1])
                continue
            if len(signal_fields) == 2 and signal_fields[0] == "tb":
                transformed_signals.append(signal_fields[-1])
            elif signal_fields[-2] == "top_module1":
                transformed_signals.append(_insert_field_before_bracket(signal_fields[-1], "_dut"))
            elif signal_fields[-2] == "good1" and signal_fields[-1] in ori_mismatch_columns:
                transformed_signals.append(_insert_field_before_bracket(signal_fields[-1], "_ref"))
            else:
                transformed_signals.append(signal_fields[-2] + "_" + signal_fields[-1])
    elif benchmark in RTLLM2_STYLE:
        dut_instances = {"uut", "dut"}
        ref_instances = {"ref_module", "ref_model"}
        for signal in vcd.signals:
            signal_fields = signal.split(".")
            if signal_fields[-1] == "clk":
                transformed_signals.append(signal_fields[-1])
                continue
            if len(signal_fields) == 2 and signal_fields[0] == f"{design}_tb":
                transformed_signals.append(signal_fields[-1])
            elif signal_fields[-2] in dut_instances:
                transformed_signals.append(_insert_field_before_bracket(signal_fields[-1], "_dut"))
            elif signal_fields[-2] in ref_instances and signal_fields[-1] in ori_mismatch_columns:
                transformed_signals.append(_insert_field_before_bracket(signal_fields[-1], "_ref"))
            else:
                transformed_signals.append(signal_fields[-2] + "_" + signal_fields[-1])

    assert len(transformed_signals) == n_col

    df = pd.DataFrame(matrix, columns=[i.split(".")[-1] for i in transformed_signals])
    if benchmark in RTLLM2_STYLE:
        clock_candidates = ["clk", "CLK", "clock", "clk_tb", "wclk", "rclk", "clk_a", "clk_b"]
        clock_col = next((col for col in clock_candidates if col in df.columns), None)
        if clock_col is not None:
            df = df.dropna(subset=[clock_col])
        else:
            df = df.dropna(how="all")
    else:
        df = df.dropna(subset="clk")
    df = df.ffill()
    df = df.loc[:, ~df.columns.duplicated()]

    ori_mismatch_columns_dut = [
        i
        for i in df.columns
        if any((j == get_raw_signal_name(i) and ("_dut" in i)) for j in ori_mismatch_columns)
    ]
    ori_mismatch_columns_ref = [
        i
        for i in df.columns
        if any((j == get_raw_signal_name(i) and ("_ref" in i)) for j in ori_mismatch_columns)
    ]
    ori_mismatch_columns_dut = sorted(ori_mismatch_columns_dut)
    ori_mismatch_columns_ref = sorted(ori_mismatch_columns_ref)
    mismatch_columns = [
        i
        for i in df.columns
        if any((j in i and ("_dut" in i or "_ref" in i)) for j in mismatch_columns)
    ]
    if benchmark in RTLLM2_STYLE:
        mismatch_columns = [i for i in mismatch_columns if i in df.columns]
        ori_mismatch_columns_dut = [i for i in ori_mismatch_columns_dut if i in df.columns]
        ori_mismatch_columns_ref = [i for i in ori_mismatch_columns_ref if i in df.columns]
        if df.empty:
            return "[Warning] No waveform samples were available in the RTLLM2 VCD after filtering.\n"
        if not mismatch_columns:
            return "[Warning] No requested mismatch/traced signals were found in the RTLLM2 VCD.\n"

    first_row = df.loc[0:1][mismatch_columns]
    tail_rows = df.loc[1 : offset + 1][mismatch_columns].drop_duplicates(keep="first")
    if offset + window_size > df.shape[0]:
        future_rows = df.loc[offset + 1 :][mismatch_columns]
    else:
        future_rows = df.loc[offset + 1 : offset + window_size][mismatch_columns]

    if offset > window_size:
        df = pd.concat([first_row, tail_rows])[-window_size:]
    else:
        df = pd.concat([first_row, tail_rows])
    if benchmark in RTLLM2_STYLE and df.empty:
        start = max(0, offset - window_size)
        end = offset + window_size
        df = df.loc[start:end][mismatch_columns].drop_duplicates(keep="first")
        future_rows = df
    if benchmark in RTLLM2_STYLE and df.empty:
        return "[Warning] No waveform rows were found near the RTLLM2 mismatch timestamp.\n"
    if benchmark in RTLLM2_STYLE:
        df = _rtllm2_map_dataframe(df, _rtllm2_table_value_to_hex)
    else:
        df = df.astype(int).astype(str).applymap(
            lambda x: binary_string_to_hex(x) if x != "-999" else "x"
        )

    print(ori_mismatch_columns_ref, ori_mismatch_columns_dut, mismatch_columns)
    different_at_last = False
    for s_dut in ori_mismatch_columns_dut:
        for s_ref in ori_mismatch_columns_ref:
            if get_raw_signal_name(s_ref) != get_raw_signal_name(s_dut):
                continue
            if benchmark in RTLLM2_STYLE and (s_ref not in df.columns or s_dut not in df.columns):
                continue
            if df.empty:
                continue
            if df[s_ref].iloc[-1] != df[s_dut].iloc[-1]:
                different_at_last = True
                break
    if not different_at_last and (benchmark not in RTLLM2_STYLE or df.shape[0] > 1):
        df = df.drop(df.index[-1])

    df = df.sort_index(axis=1)
    df.index.names = ["time(ns)"]
    binary_string_mismatch = {}
    if benchmark in RTLLM2_STYLE and df.empty:
        return "[Warning] No RTLLM2 waveform rows remained after mismatch-window filtering.\n"
    for ms in mismatch_columns:
        if ms not in ori_mismatch_columns_dut and ms not in ori_mismatch_columns_ref:
            continue
        if bool(re.search(r"\[\d+:0\]", ms)):
            try:
                ms_binary = "".join(bin(int(c, 16))[2:].zfill(4) for c in df.iloc[-1][ms])
                binary_string_mismatch[ms] = ms_binary
            except Exception:
                binary_string_mismatch[ms] = str(df.iloc[-1][ms])
                print("Failed to transform to binary ", ms, " target line: ", df.iloc[-1][ms])
        else:
            binary_string_mismatch[ms] = str(df.iloc[-1][ms])
    binary_string_mismatch = dict(sorted(binary_string_mismatch.items()))

    waveform = (
        "### First mismatched signals time(ns) Trace ###\n"
        + df.to_string(header=True, index=True)
        + "\n### First mismatched signals time(ns) End ###\n"
    )
    if len(binary_string_mismatch) != 0:
        waveform += "The values of mismatched signals at the first mismatched signal time above:\n"
        for ms, bin_signal in binary_string_mismatch.items():
            waveform += ms + ": " + bin_signal + "\n"

    if df.shape[0] < window_size:
        print("data frame shape = ", df.shape[0], " ", window_size)
        df = pd.concat([first_row, tail_rows, future_rows])
        if df.shape[0] > window_size + 2:
            df = df[-(window_size + 2) :]
        if benchmark in RTLLM2_STYLE:
            df = _rtllm2_map_dataframe(df, _rtllm2_table_value_to_hex)
        else:
            df = df.astype(int).astype(str).applymap(
                lambda x: binary_string_to_hex(x) if x != "-999" else "x"
            )
        df = df.sort_index(axis=1)
        df.index.names = ["time(ns)"]
        waveform += (
            "\n### Mismatched signals time(ns) Trace After the First Mismatch ###\n"
            + df.to_string(header=True, index=True)
            + "\n### Mismatched signals time(ns) Trace After the First Mismatch End ###\n"
        )
    return waveform


def tabular_via_dataframe_realbench(
    benchmark,
    design,
    vcd_path,
    offset: int,
    mismatch_columns: list[str],
    window_size: int = 8,
    ori_mismatch_columns: list[str] | None = None,
):
    import numpy as np
    import pandas as pd
    from vcdvcd import VCDVCD

    ori_mismatch_columns = ori_mismatch_columns or []
    ori_mismatch_raw_columns = {get_raw_signal_name(i) for i in ori_mismatch_columns}
    vcd = VCDVCD(vcd_path)
    top_level_raw_columns = {
        get_raw_signal_name(signal.split(".")[-1])
        for signal in vcd.signals
        if len(signal.split(".")) == 2 and signal.split(".")[0].startswith("tb")
    }
    transformed_signals = []
    for signal in vcd.signals:
        signal_fields = signal.split(".")
        signal_name = signal_fields[-1]
        signal_raw_name = get_raw_signal_name(signal_name)
        if signal_fields[-1] == "clk":
            transformed_signals.append("clk")
            continue
        if len(signal_fields) == 2 and signal_fields[0].startswith("tb"):
            transformed_signals.append(signal_name)
        elif signal_fields[-2] == "top_module1":
            if signal_raw_name in top_level_raw_columns and signal_raw_name not in ori_mismatch_raw_columns:
                transformed_signals.append(signal_name)
            else:
                transformed_signals.append(_insert_field_before_bracket(signal_name, "_dut"))
        elif signal_fields[-2] == "good1" and signal_raw_name in ori_mismatch_raw_columns:
            transformed_signals.append(_insert_field_before_bracket(signal_name, "_ref"))
        elif signal_fields[-2] == "good1" and signal_raw_name in top_level_raw_columns:
            transformed_signals.append(signal_name)
        else:
            transformed_signals.append(signal_fields[-2] + "_" + signal_name)

    signal_columns = [i.split(".")[-1] for i in transformed_signals]
    id_to_column = {}
    for ref, column in zip(vcd.signals, signal_columns):
        symbol = vcd.references_to_ids.get(ref)
        if symbol is not None:
            old_column = id_to_column.get(symbol)
            old_is_io_alias = old_column is not None and ("_dut" in old_column or "_ref" in old_column)
            new_is_io_alias = "_dut" in column or "_ref" in column
            if old_column is None or (new_is_io_alias and not old_is_io_alias):
                id_to_column[symbol] = column

    events = _realbench_parse_vcd_events_in_file_order(vcd_path, id_to_column)
    if not events:
        return "[Warning] No RealBench waveform events were found in the VCD.\n"

    rows = []
    current_values = {column: np.nan for column in signal_columns}
    current_ts = None
    event_in_ts = -1
    for ts, column, value in events:
        if ts != current_ts:
            current_ts = ts
            event_in_ts = 0
        else:
            event_in_ts += 1
        current_values[column] = value
        row = dict(current_values)
        row["_time"] = ts
        row["_event"] = event_in_ts
        row["_display_time"] = f"{ts}#{event_in_ts}"
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.set_index("_display_time")
    clock_candidates = ["clk", "CLK", "clock", "clk_tb", "wclk", "rclk", "clk_a", "clk_b"]
    clock_col = next((col for col in clock_candidates if col in df.columns), None)
    if clock_col is not None:
        df = df.dropna(subset=[clock_col])
    else:
        df = df.dropna(how="all")
    df = df.ffill()
    df = df.loc[:, ~df.columns.duplicated()]

    ori_mismatch_columns_dut = sorted(
        i
        for i in df.columns
        if any((j == get_raw_signal_name(i) and ("_dut" in i)) for j in ori_mismatch_columns)
    )
    ori_mismatch_columns_ref = sorted(
        i
        for i in df.columns
        if any((j == get_raw_signal_name(i) and ("_ref" in i)) for j in ori_mismatch_columns)
    )
    mismatch_raw_columns = {get_raw_signal_name(i) for i in mismatch_columns}
    table_columns = []
    for column in df.columns:
        column_raw = get_raw_signal_name(column)
        if column_raw not in mismatch_raw_columns:
            continue
        if "_dut" in column or "_ref" in column or column_raw in top_level_raw_columns:
            table_columns.append(column)
    table_columns = [i for i in table_columns if i in df.columns]
    if not table_columns:
        return "[Warning] No requested RealBench mismatch/traced signals were found in the VCD.\n"

    visible_diff_time = None
    visible_diff_index = None
    visible_diff_pair = None
    for s_dut in ori_mismatch_columns_dut:
        for s_ref in ori_mismatch_columns_ref:
            if get_raw_signal_name(s_ref) != get_raw_signal_name(s_dut):
                continue
            if s_dut not in df.columns or s_ref not in df.columns:
                continue
            comparable = df[[s_dut, s_ref, "_time"]].dropna()
            diff_rows = comparable[comparable[s_dut] != comparable[s_ref]]
            if not diff_rows.empty:
                candidate_time = int(diff_rows["_time"].iloc[0])
                candidate_index = str(diff_rows.index[0])
                if visible_diff_time is None or candidate_time < visible_diff_time:
                    visible_diff_time = candidate_time
                    visible_diff_index = candidate_index
                    visible_diff_pair = (s_dut, s_ref)

    start = max(0, offset - window_size)
    end = min(int(df["_time"].max()) if not df.empty else offset, offset + window_size)
    window_df = df[(df["_time"] >= start) & (df["_time"] <= end)][table_columns]
    window_df = window_df.drop_duplicates(keep="first")
    if window_df.empty:
        return "[Warning] No RealBench waveform rows were found near the mismatch timestamp.\n"

    mapped_df = _rtllm2_map_dataframe(window_df, _rtllm2_table_value_to_hex)
    mapped_df = mapped_df.sort_index(axis=1)
    mapped_df.index.names = ["time(ns)"]

    binary_string_mismatch = {}
    compare_cols = ori_mismatch_columns_dut + ori_mismatch_columns_ref
    for ms in compare_cols:
        if ms not in mapped_df.columns:
            continue
        if bool(re.search(r"\[\d+:0\]", ms)):
            try:
                binary_string_mismatch[ms] = "".join(
                    bin(int(c, 16))[2:].zfill(4) for c in mapped_df.iloc[-1][ms]
                )
            except Exception:
                binary_string_mismatch[ms] = str(mapped_df.iloc[-1][ms])
        else:
            binary_string_mismatch[ms] = str(mapped_df.iloc[-1][ms])

    note = (
        "[RealBench Waveform Note] RealBench testbenches may sample mismatches "
        "within the same simulation timestamp before all combinational values "
        "are visible in the VCD. If DUT and REF appear equal at the reported "
        "mismatch timestamp, treat the table as a surrounding timing window and "
        "use the mismatch log as the ground-truth failure signal. A row label like "
        "'15#3' means event/delta order #3 inside simulation time 15 ns; '#3' to "
        "'#4' is not a clock cycle and not a 5 ns delay.\n"
    )
    waveform = (
        note
        + "### RealBench mismatch-window waveform trace ###\n"
        + mapped_df.to_string(header=True, index=True)
        + "\n### RealBench mismatch-window waveform trace End ###\n"
    )

    if visible_diff_index is not None and visible_diff_pair is not None:
        s_dut, s_ref = visible_diff_pair
        waveform += (
            "\n[RealBench Visible Divergence] First visible DUT/REF difference in the VCD "
            f"is at {visible_diff_index}: {s_dut}={_rtllm2_table_value_to_hex(df.loc[visible_diff_index, s_dut])}, "
            f"{s_ref}={_rtllm2_table_value_to_hex(df.loc[visible_diff_index, s_ref])}. "
            "Because this is within the same ns timestamp, describe it as a delta-cycle/event-order "
            "difference, not as a cycle-level or nanosecond delay.\n"
        )

    if visible_diff_time is not None and not (start <= visible_diff_time <= end):
        diff_start = max(0, visible_diff_time - window_size)
        diff_end = min(int(df["_time"].max()), visible_diff_time + window_size)
        diff_df = df[(df["_time"] >= diff_start) & (df["_time"] <= diff_end)][table_columns]
        diff_df = diff_df.drop_duplicates(keep="first")
        if not diff_df.empty:
            diff_df = _rtllm2_map_dataframe(diff_df, _rtllm2_table_value_to_hex)
            diff_df = diff_df.sort_index(axis=1)
            diff_df.index.names = ["time(ns)"]
            waveform += (
                "\n### RealBench first visible DUT/REF divergence waveform trace ###\n"
                f"The first visible DUT/REF difference in the VCD is at time {visible_diff_time}.\n"
                + diff_df.to_string(header=True, index=True)
                + "\n### RealBench first visible DUT/REF divergence waveform trace End ###\n"
            )
    elif visible_diff_time is None:
        waveform += (
            "\n[RealBench VCD Visibility Warning] No visible DUT/REF divergence was "
            "found in the displayed VCD signals for the reported mismatched outputs. "
            "Do not conclude the design is correct from this table. Treat the mismatch "
            "log as ground truth; the mismatch may be caused by testbench sampling "
            "within a delta cycle, missing/internal signals not present in the selected "
            "trace, or behavior outside the displayed columns.\n"
        )

    if binary_string_mismatch:
        waveform += "The values of mismatched signals at the last displayed timestamp:\n"
        for ms, bin_signal in sorted(binary_string_mismatch.items()):
            waveform += ms + ": " + bin_signal + "\n"
    return waveform


def _realbench_parse_vcd_events_in_file_order(vcd_path, id_to_column: dict[str, str]):
    events = []
    current_time = 0
    in_definitions = True
    in_dumpvars = False

    def normalize_value(raw: str) -> str:
        raw = raw.strip()
        return raw if re.fullmatch(r"[01]+", raw) else "-999"

    with open(vcd_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line == "$enddefinitions $end":
                in_definitions = False
                continue
            if in_definitions:
                continue
            if line == "$dumpvars":
                in_dumpvars = True
                continue
            if in_dumpvars and line == "$end":
                in_dumpvars = False
                continue
            if line.startswith("#"):
                try:
                    current_time = int(line[1:])
                except ValueError:
                    pass
                continue

            if line[0] in "01xXzZ":
                value = line[0]
                symbol = line[1:]
                column = id_to_column.get(symbol)
                if column is not None:
                    events.append((current_time, column, normalize_value(value)))
                continue

            if line[0] in "bBrR":
                parts = line.split()
                if len(parts) < 2:
                    continue
                value = parts[0][1:]
                symbol = parts[1]
                column = id_to_column.get(symbol)
                if column is not None:
                    events.append((current_time, column, normalize_value(value)))

    return events


def parse_mismatch(test_output: str):
    mismatch = {}
    pattern = re.compile(
        r"Output\s+'(?P<signal>[^']+)'.*?First mismatch occurred at time\s+(?P<time>\d+)",
        re.IGNORECASE,
    )
    for line in test_output.split("\n"):
        match = pattern.search(line)
        if match:
            mismatch[match.group("signal")] = int(match.group("time"))

    if not mismatch:
        return [], 0

    first_mismatch_timestep = min(mismatch.values())
    return list(mismatch.keys()), first_mismatch_timestep


def get_tabular(
    benchmark,
    design,
    method: str,
    vcd_path: str,
    mismatch_columns: list[str],
    offset: int,
    window_size: int = 20,
    ori_mismatch_columns: list[str] | None = None,
):
    ori_mismatch_columns = ori_mismatch_columns or []
    vcd_file = Path(vcd_path)
    with vcd_file.open("r") as f:
        waveform = f.read()

    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f"{vcd_file.stem}_tabular_",
        suffix=".vcd",
        dir=vcd_file.parent,
        text=True,
    )
    os.close(tmp_fd)
    tmp_vcd_path = Path(tmp_name)
    try:
        with tmp_vcd_path.open("w") as f:
            f.write(waveform)
            f.seek(0)

        gen_func = {
            "callback": tabular_via_callback,
            "dataframe": tabular_via_dataframe,
        }.get(method)
        if gen_func is None:
            raise Exception(f"get tabular do not support {method} method.")
        if _is_realbench(benchmark):
            return tabular_via_dataframe_realbench(
                benchmark, design, str(tmp_vcd_path), offset, mismatch_columns, window_size, ori_mismatch_columns
            )
        if benchmark == 'verilogEval':
            return gen_func(
            benchmark, design, str(tmp_vcd_path), offset, mismatch_columns, window_size, ori_mismatch_columns
        )
        elif benchmark in RTLLM2_STYLE:
            return gen_func(
            benchmark, design, str(tmp_vcd_path), offset, mismatch_columns, window_size, ori_mismatch_columns
        )
    finally:
        tmp_vcd_path.unlink(missing_ok=True)


def _check_functionality(vvp_output: str) -> bool:
    """Return True if the simulation log reports zero mismatches."""

    lines = vvp_output.splitlines()
    mismatches = None
    for line in lines:
        if re.match(r"^Mismatches:", line):
            print(line)
            mismatches = int(line.split()[1])
            break
        if re.match(r"^Hint: Total mismatched samples is ", line):
            print(line)
            mismatches = int(line.split()[5])
            break

    print("mismatches = ", mismatches)
    assert mismatches is not None
    return mismatches == 0


def _get_input_ports(verilog_code: str) -> list[str]:
    """Mirror VerilogToolKits.get_input_ports for standalone use."""

    return _get_ports_by_direction(verilog_code, "input")


def _get_output_ports(verilog_code: str) -> list[str]:
    return _get_ports_by_direction(verilog_code, "output")


def _get_ports_by_direction(verilog_code: str, direction: str) -> list[str]:
    ports = []
    for line in verilog_code.splitlines():
        line = line.split("//", 1)[0].strip()
        if not re.search(r"\b" + re.escape(direction) + r"\b", line):
            continue
        line = re.sub(r".*\b" + re.escape(direction) + r"\b", "", line, count=1)
        line = line.split(";", 1)[0].replace(",", " ")
        for token in line.split():
            token = re.sub(r"^(?:\[[^\]]+\])+", "", token)
            token = token.strip("();")
            if not token or token in {"logic", "reg", "wire", "signed"}:
                continue
            if re.match(r"^[a-zA-Z_]\w*$", token):
                ports.append(token)
    return ports


def _is_timeout_log(simulation_log: str) -> bool:
    return bool(re.search(r"\b(timeout|timed out)\b", simulation_log, re.IGNORECASE))


def _format_timeout_waveform_table(
    benchmark,
    design,
    verilog_code: str,
    vcd_path: str | os.PathLike[str],
    window_size: int = 30,
) -> str:
    from vcdvcd import VCDVCD

    vcd = VCDVCD(str(vcd_path))
    dut_instances = {"uut", "dut"}
    ref_instances = {"ref_module", "ref_model"}
    input_ports = _get_input_ports(verilog_code)
    output_ports = _get_output_ports(verilog_code)
    protocol_keywords = {
        "clk",
        "rst",
        "reset",
        "start",
        "valid",
        "ready",
        "done",
        "enable",
        "en",
        "cnt",
        "count",
        "counter",
        "state",
        "shift",
        "serial",
        "parallel",
        "data",
    }
    desired_raw = set(input_ports + output_ports)

    selected = []
    selected_columns = set()
    for signal in vcd.signals:
        signal_fields = signal.split(".")
        raw_name = signal_fields[-1]
        base_name = re.sub(r"\[.*\]", "", raw_name)
        if base_name.startswith("wave_") or base_name.startswith("tb_"):
            continue
        if base_name in desired_raw or any(keyword in base_name.lower() for keyword in protocol_keywords):
            if len(signal_fields) >= 2 and signal_fields[-2] in dut_instances:
                column = _insert_field_before_bracket(raw_name, "_dut")
            elif len(signal_fields) >= 2 and signal_fields[-2] in ref_instances:
                column = _insert_field_before_bracket(raw_name, "_ref")
            elif len(signal_fields) == 2 and signal_fields[0] == f"{design}_tb":
                column = raw_name
            else:
                column = signal_fields[-2] + "_" + raw_name if len(signal_fields) >= 2 else raw_name
            if column in selected_columns:
                continue
            selected_columns.add(column)
            selected.append((signal, column))

    if not selected:
        return "[Warning] No useful RTLLM2 timeout signals were found in the VCD.\n"

    tv_by_column = {}
    timestamps = set()
    for signal, column in selected:
        symbol = vcd.references_to_ids[signal]
        tv_by_column[column] = vcd.data[symbol].tv
        timestamps.update(ts for ts, _value in tv_by_column[column])

    if not timestamps:
        return "[Warning] No RTLLM2 timeout waveform events were found in the VCD.\n"

    sorted_times = sorted(timestamps)
    display_times = sorted(set(sorted_times[:5] + sorted_times[-window_size:]))
    table_values = {column: {} for _signal, column in selected}
    for _signal, column in selected:
        cur_value = None
        tv_index = 0
        tv = tv_by_column[column]
        for ts in display_times:
            while tv_index < len(tv) and tv[tv_index][0] <= ts:
                cur_value = tv[tv_index][1]
                tv_index += 1
            table_values[column][ts] = _rtllm2_table_value_to_hex(cur_value)

    header = ["time(ns)"] + [column for _signal, column in selected]
    rows = [header]
    for ts in display_times:
        rows.append([str(ts)] + [table_values[column][ts] for _signal, column in selected])

    widths = [max(len(row[idx]) for row in rows) for idx in range(len(header))]
    table = "\n".join(
        " ".join(row[idx].rjust(widths[idx]) for idx in range(len(row))) for row in rows
    )

    return (
        "### RTLLM2 Timeout Waveform Trace ###\n"
        "The simulation timed out before a normal mismatch timestamp was reported. "
        "The table below shows the first few and last waveform events for input, output, "
        "and common protocol/state signals.\n"
        + table
        + "\n### RTLLM2 Timeout Waveform Trace End ###\n"
    )


def waveform_trace_tool(
    benchmark,
    design,
    verilog_code: str,
    simulation_log: str,
    vcd_path: str | os.PathLike[str] = "wave.vcd",
    trace_level: int = 2,
    workdir: str | os.PathLike[str] | None = None,
) -> str:
    """Trace mismatched waveforms and related Verilog logic.

    Args:
        verilog_code: Generated DUT Verilog/SystemVerilog module source.
        simulation_log: Output text from the simulator/function checker. It
            must contain VerilogCoder-style mismatch lines, for example
            ``Hint: Output 'z' has ... First mismatch occurred at time ...``.
        vcd_path: Path to the ``wave.vcd`` generated by the same simulation.
            The simulation log alone is not enough to reconstruct waveforms.
        trace_level: AST backtrace depth for upstream control signals. Start
            from 2, and increase if the returned trace is not enough.
        workdir: Optional directory for the temporary Verilog file used by
            PyVerilog AST parsing.

    Returns:
        A string in the same format as VerilogCoder's original
        ``VerilogToolKits.waveform_trace_tool`` output.
    """

    vcd_path = Path(vcd_path)
    if not vcd_path.exists():
        return (
            "[Error] wave.vcd is not found! Please complete the verilog code "
            "and run the verilog_simulation_tool first!"
        )
    if trace_level <= 1:
        return "[Error] trace_level should be larger than 1."

    if benchmark in RTLLM2_STYLE and _is_timeout_log(simulation_log):
        input_ports = _get_input_ports(verilog_code)
        output_ports = _get_output_ports(verilog_code)
        waveform_table_str = _format_timeout_waveform_table(
            benchmark=benchmark,
            design=design,
            verilog_code=verilog_code,
            vcd_path=vcd_path,
        )
        logic_str = "[Verilog of DUT]:\n```verilog\n" + verilog_code + "\n```\n"
        timeout_hint = (
            "[RTLLM2 Timeout Debug]: The simulator reported a timeout, so no first "
            "mismatch timestamp was available. Focus on whether the DUT ever leaves "
            "reset, whether counters/state advance, and whether valid/done/ready-style "
            "signals are asserted at the expected cycle.\n"
            + "[Testbench Input Port Signal to Module]: "
            + ", ".join(input_ports)
            + "\n[Output Port Signal from Module]: "
            + ", ".join(output_ports)
            + "\n[Table Waveform in hexadecimal format]\n"
            + waveform_table_str
            + "\n\nThought: Correct the functional issue that prevents the testbench "
            "from reaching completion, then run verilog_simulation_tool again."
        )
        return logic_str + timeout_hint

    if _check_functionality(simulation_log):
        print("No mismatched signals")
        return "[Waveform Tracer]: No mismatched signals!"

    temp_context = None
    try:
        if workdir is None:
            temp_context = tempfile.TemporaryDirectory(prefix="waveform_trace_")
            workdir_path = Path(temp_context.name)
        else:
            workdir_path = Path(workdir)
            workdir_path.mkdir(parents=True, exist_ok=True)

        completed_verilog_file_path = workdir_path / "test.v"
        completed_verilog_file_path.write_text(verilog_code, encoding="utf-8")

        print("Creating new AST tree graph...")
        graph_tracer = DebugGraph([str(completed_verilog_file_path)])

        print("Get mismatched signal...")
        mismatch_columns, offset = parse_mismatch(test_output=simulation_log)
        if not mismatch_columns and _is_realbench(benchmark):
            mismatch_columns = _get_output_ports(verilog_code)
            print(
                "RealBench log has no per-signal first-mismatch line; "
                f"fallback to output ports: {mismatch_columns}"
            )
        ori_mismatch_columns = list(mismatch_columns)

        print("Trace graph signal...")
        traced_signals_map, signal_level_tracer = graph_tracer.get_k_control_signals(
            target_signals=mismatch_columns,
            k=trace_level,
            signal_only=True,
        )

        traced_signal_str = "[Signal Traces] Backtrace control signal relations.\n"
        for bt in range(len(signal_level_tracer) - 1, -1, -1):
            if bt == len(signal_level_tracer) - 1:
                for signal_rel in signal_level_tracer[bt]:
                    traced_signal_str += signal_rel + "\n"

            header_space = "-" * (len(signal_level_tracer) - 1 - bt)
            for signal_rel in signal_level_tracer[bt]:
                traced_signal_str += header_space + signal_rel
                if bt == 0:
                    traced_signal_str += " (*last output port level)"
                traced_signal_str += "\n"
        traced_signal_str += "\n"

        all_traced_signals = [str(k) for k in traced_signals_map.keys()]
        input_ports = _get_input_ports(verilog_code)
        for input_port in input_ports:
            if input_port not in all_traced_signals:
                all_traced_signals.append(input_port)

        print("Get table waveform...")
        waveform_table_str = get_tabular(
            benchmark,
            design,
            method="dataframe",
            vcd_path=str(vcd_path),
            mismatch_columns=all_traced_signals,
            offset=offset,
            ori_mismatch_columns=ori_mismatch_columns,
        )

        waveform_table_str = (
            "[Siganl Waveform]: <signal>_tb is the given testbench signal and can not be changed! "
            "<signal>_ref is the golden, and <signal>_dut is the generated verilog file waveform. Check "
            "the mismatched signal waveform and its traced signals. The clock cycle (clk) is 10ns and "
            "toggles every 5ns. \n'-' means unknown during simulation. If the '-' is the reason of "
            "mismatched signal, please check the reset and assignment block.\n"
            + "[Testbench Input Port Signal to Module]: "
            + ", ".join(input_ports)
            + "\n[Traced Signals]: "
            + ", ".join(all_traced_signals)
            + "\n[Table Waveform in hexadecimal format]\n"
            + waveform_table_str
        )

        logic_str = "[Verilog of DUT]:\n```verilog\n" + verilog_code + "\n```\n"

        hint = (
            "\n\n[Note] You can not change the [testbench input signal]: ("
            + ", ".join(input_ports)
            + ")! Modify the module implementation considering the input signals."
            "\n[Hint] Firstly, identify the time of mismatched signals, and only focus on the "
            "mistmatched signals in the waveform firstly."
            "Then, explain the related signals and their transitions in the waveform table. "
            "Don't correct signals without mismatch in the table waveforms."
            "If the information is not enough for correct the functional error, "
            "try to trace more relevant signals using trace_level >"
            + str(trace_level)
            + " for waveform_trace_tool."
        )

        if offset <= 5:
            hint += (
                "\n\n[Debug report]: The mismatch happened near the beginning, so initialization/reset is a possible hypothesis. Verify applicability before using it. "
                "initial value for mismatched signal.\n"
                "### Example of initialize the signal to 0 ###\n\n"
                "logic [3:0] a;\ninitial\n  a=4'b0000;\n\n"
                "### End example ###"
            )

        return (
            logic_str
            + waveform_table_str
            + hint
            + "\n\nThought: If you know how to correct the functional error, start to correct the "
            "code and run verilog_simulation_tool again."
        )
    finally:
        if temp_context is not None:
            temp_context.cleanup()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone waveform_trace_tool.")
    parser.add_argument("--verilog-file", required=True, help="Generated DUT Verilog file.")
    parser.add_argument("--simulation-log-file", required=True, help="Simulator log file.")
    parser.add_argument("--vcd-file", default="wave.vcd", help="VCD waveform file.")
    parser.add_argument("--trace-level", type=int, default=2, help="AST backtrace depth.")
    parser.add_argument("--workdir", default=None, help="Optional temp working directory.")
    args = parser.parse_args()

    verilog_code = Path(args.verilog_file).read_text(encoding="utf-8")
    simulation_log = Path(args.simulation_log_file).read_text(encoding="utf-8")
    print(
        waveform_trace_tool(
            verilog_code=verilog_code,
            simulation_log=simulation_log,
            vcd_path=args.vcd_file,
            trace_level=args.trace_level,
            workdir=args.workdir,
        )
    )


if __name__ == "__main__":
    _main()
