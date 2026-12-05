(* GVL_Vision - exchanged with Python over OPC UA (tick it Read/Write in the Symbol Configuration) *)
VAR_GLOBAL
    (* Written by Python *)
    xNewPart       : BOOL;  (* request: a new part has been inspected *)
    xVerdictNOK    : BOOL;  (* TRUE = bad part, written BEFORE xNewPart *)
    xHeartbeat     : BOOL;  (* toggled every 0.5 s while Python is alive *)
    xReset         : BOOL;  (* clears counters, queue and pending releases *)

    (* Written by the PLC *)
    xAck           : BOOL;  (* request accepted *)
    xVisionFault   : BOOL;  (* no heartbeat for 2 s *)
    iCountOK       : INT;
    iCountNOK      : INT;
    iCountFailSafe : INT;   (* boxes rejected because no verdict existed *)
    iQueueLen      : INT;   (* verdicts waiting in the FIFO *)
    iPending       : INT;   (* boxes still to release from conveyor 1 *)
END_VAR
