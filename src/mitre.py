"""Approximate MITRE ATT&CK tactic for each NSL-KDD attack category."""

TACTICS = {
    "DoS": "Impact (TA0040)",
    "Probe": "Reconnaissance (TA0043)",
    "R2L": "Initial Access (TA0001)",
    "U2R": "Privilege Escalation (TA0004)",
}


def tactic_for(category: str) -> str:
    return TACTICS.get(category, "Unknown")
