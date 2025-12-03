"""
Logging analyzer utility to track and identify redundant/overkill logs.
Tracks all print() and logger calls with metadata for analysis.
"""

import logging
import sys
import traceback
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import json
import os


class LogTracker:
    """Tracks all logging calls to identify redundancy."""
    
    def __init__(self, log_file: str = "log_analysis.json"):
        self.log_file = log_file
        self.logs: List[Dict] = []
        self.print_calls: List[Dict] = []
        self.logger_calls: List[Dict] = []
        self.duplicate_pairs: List[Dict] = []
        self.message_counts: Dict[str, int] = defaultdict(int)
        self.module_counts: Dict[str, int] = defaultdict(int)
        self.function_counts: Dict[str, int] = defaultdict(int)
        
    def track_print(self, message: str, level: str = "INFO"):
        """Track a print() call."""
        frame = sys._getframe(1)
        module = frame.f_globals.get('__name__', 'unknown')
        function = frame.f_code.co_name
        filename = os.path.basename(frame.f_code.co_filename)
        line_no = frame.f_lineno
        
        log_entry = {
            "type": "print",
            "level": level,
            "message": message[:200],  # Truncate long messages
            "module": module,
            "function": function,
            "file": filename,
            "line": line_no,
            "timestamp": datetime.now().isoformat()
        }
        
        self.print_calls.append(log_entry)
        self.logs.append(log_entry)
        self.message_counts[message[:100]] += 1
        self.module_counts[module] += 1
        self.function_counts[f"{module}.{function}"] += 1
        
        # Check for duplicate logger call
        self._check_duplicates(log_entry)
        
    def track_logger(self, level: str, message: str):
        """Track a logger call."""
        frame = sys._getframe(1)
        module = frame.f_globals.get('__name__', 'unknown')
        function = frame.f_code.co_name
        filename = os.path.basename(frame.f_code.co_filename)
        line_no = frame.f_lineno
        
        log_entry = {
            "type": "logger",
            "level": level,
            "message": message[:200],
            "module": module,
            "function": function,
            "file": filename,
            "line": line_no,
            "timestamp": datetime.now().isoformat()
        }
        
        self.logger_calls.append(log_entry)
        self.logs.append(log_entry)
        self.message_counts[message[:100]] += 1
        self.module_counts[module] += 1
        self.function_counts[f"{module}.{function}"] += 1
        
        # Check for duplicate print call
        self._check_duplicates(log_entry)
    
    def _check_duplicates(self, new_entry: Dict):
        """Check if this log has a duplicate (both print and logger)."""
        message_key = new_entry["message"][:100]
        
        if new_entry["type"] == "print":
            # Check if there's a matching logger call nearby
            for log_entry in self.logger_calls[-10:]:  # Check last 10 logger calls
                if (log_entry["message"][:100] == message_key and 
                    log_entry["module"] == new_entry["module"] and
                    abs(log_entry["line"] - new_entry["line"]) < 5):
                    self.duplicate_pairs.append({
                        "print": new_entry,
                        "logger": log_entry,
                        "module": new_entry["module"],
                        "function": new_entry["function"],
                        "file": new_entry["file"]
                    })
                    break
        else:  # logger call
            # Check if there's a matching print call nearby
            for print_entry in self.print_calls[-10:]:  # Check last 10 print calls
                if (print_entry["message"][:100] == message_key and 
                    print_entry["module"] == new_entry["module"] and
                    abs(print_entry["line"] - new_entry["line"]) < 5):
                    self.duplicate_pairs.append({
                        "print": print_entry,
                        "logger": new_entry,
                        "module": new_entry["module"],
                        "function": new_entry["function"],
                        "file": new_entry["file"]
                    })
                    break
    
    def generate_report(self) -> Dict:
        """Generate analysis report."""
        # Find most frequent messages
        frequent_messages = sorted(
            self.message_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:20]
        
        # Find modules with most logs
        top_modules = sorted(
            self.module_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        # Find functions with most logs
        top_functions = sorted(
            self.function_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:15]
        
        report = {
            "summary": {
                "total_logs": len(self.logs),
                "print_calls": len(self.print_calls),
                "logger_calls": len(self.logger_calls),
                "duplicate_pairs": len(self.duplicate_pairs),
                "unique_modules": len(self.module_counts),
                "unique_functions": len(self.function_counts)
            },
            "duplicates": self.duplicate_pairs,
            "frequent_messages": [
                {"message": msg[:100], "count": count}
                for msg, count in frequent_messages
            ],
            "top_modules": [
                {"module": module, "count": count}
                for module, count in top_modules
            ],
            "top_functions": [
                {"function": func, "count": count}
                for func, count in top_functions
            ],
            "all_logs": self.logs[-100:]  # Last 100 logs for context
        }
        
        return report
    
    def save_report(self):
        """Save analysis report to file."""
        report = self.generate_report()
        
        # Save JSON
        with open(self.log_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Save human-readable summary
        summary_file = self.log_file.replace('.json', '_summary.txt')
        with open(summary_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("LOG ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("SUMMARY:\n")
            f.write(f"  Total logs: {report['summary']['total_logs']}\n")
            f.write(f"  Print calls: {report['summary']['print_calls']}\n")
            f.write(f"  Logger calls: {report['summary']['logger_calls']}\n")
            f.write(f"  Duplicate pairs (both print + logger): {report['summary']['duplicate_pairs']}\n")
            f.write(f"  Unique modules: {report['summary']['unique_modules']}\n")
            f.write(f"  Unique functions: {report['summary']['unique_functions']}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("REDUNDANT LOGS (Both print() and logger for same message):\n")
            f.write("=" * 80 + "\n")
            for i, dup in enumerate(report['duplicates'][:30], 1):
                f.write(f"\n{i}. {dup['module']}.{dup['function']} ({dup['file']})\n")
                f.write(f"   Print (line {dup['print']['line']}): {dup['print']['message'][:80]}\n")
                f.write(f"   Logger (line {dup['logger']['line']}): {dup['logger']['message'][:80]}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("MOST FREQUENT MESSAGES (Potential overkill):\n")
            f.write("=" * 80 + "\n")
            for i, msg in enumerate(report['frequent_messages'], 1):
                f.write(f"{i}. [{msg['count']}x] {msg['message']}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("TOP MODULES BY LOG COUNT:\n")
            f.write("=" * 80 + "\n")
            for i, mod in enumerate(report['top_modules'], 1):
                f.write(f"{i}. {mod['module']}: {mod['count']} logs\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("TOP FUNCTIONS BY LOG COUNT:\n")
            f.write("=" * 80 + "\n")
            for i, func in enumerate(report['top_functions'], 1):
                f.write(f"{i}. {func['function']}: {func['count']} logs\n")
        
        print(f"\n📊 Log analysis saved:")
        print(f"   JSON: {self.log_file}")
        print(f"   Summary: {summary_file}")


# Global tracker instance
_tracker: Optional[LogTracker] = None


def init_log_tracker(log_file: str = "log_analysis.json"):
    """Initialize the global log tracker."""
    global _tracker
    _tracker = LogTracker(log_file)
    return _tracker


def get_tracker() -> Optional[LogTracker]:
    """Get the global log tracker."""
    return _tracker


def track_print(message: str, level: str = "INFO"):
    """Track a print call."""
    if _tracker:
        _tracker.track_print(message, level)


def track_logger(level: str, message: str):
    """Track a logger call."""
    if _tracker:
        _tracker.track_logger(level, message)

