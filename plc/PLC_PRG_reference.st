(* NOTE: this is the FIRST version of the logic, in ST, kept as a readable reference.
   The program actually running on the PLC is the Ladder PLC_PRG in InspectionStation.xml
   (PLCopenXML export), which also contains the Emitter rung (TP tpEmit -> GVL_IO.Emitter_Emit). *)

(* PLC_PRG in Structured Text - REFERENCE ONLY.
   It does exactly what the 22 Ladder rungs in the guide do, in the same order.
   Use it to check your Ladder, or paste it into an ST program if a rung will not draw. *)
PROGRAM PLC_PRG
VAR
    rtHb, rtNewPart, rtPusher : R_TRIG;
    ftHb, ftGate              : F_TRIG;
    tonWatchdog               : TON;
    fbFifo                    : FB_FifoBool;
    xHbUp, xHbDown            : BOOL;
    xNewPartPulse, xAccept    : BOOL;
    xGatePassed, xBoxAtPusher : BOOL;
    xReject, xPushing         : BOOL;
    iReleasePending           : INT;
END_VAR

(* --- Rungs 1-3: watchdog on the Python heartbeat --- *)
rtHb(CLK := GVL_Vision.xHeartbeat);   xHbUp   := rtHb.Q;
ftHb(CLK := GVL_Vision.xHeartbeat);   xHbDown := ftHb.Q;
tonWatchdog(IN := NOT xHbUp AND NOT xHbDown, PT := T#2S);
GVL_Vision.xVisionFault := tonWatchdog.Q;

(* --- Rungs 4-8: handshake with Python --- *)
rtNewPart(CLK := GVL_Vision.xNewPart);
xNewPartPulse := rtNewPart.Q;
xAccept := xNewPartPulse AND NOT GVL_Vision.xVisionFault AND NOT fbFifo.xFull;
IF xAccept THEN
    GVL_Vision.xAck := TRUE;
END_IF
IF NOT GVL_Vision.xNewPart THEN
    GVL_Vision.xAck := FALSE;
END_IF
IF xAccept THEN
    iReleasePending := iReleasePending + 1;
END_IF

(* --- Rungs 9-12: indexing gate on conveyor 1 --- *)
ftGate(CLK := GVL_IO.S_Gate);
xGatePassed := ftGate.Q;
IF xGatePassed THEN
    iReleasePending := iReleasePending - 1;
END_IF
IF iReleasePending < 0 THEN
    iReleasePending := 0;
END_IF
GVL_IO.Conv_Entry := (iReleasePending > 0) AND NOT GVL_Vision.xVisionFault;

(* --- Rungs 13-14: box at the reject station, FIFO --- *)
rtPusher(CLK := GVL_IO.S_Pusher);
xBoxAtPusher := rtPusher.Q;
fbFifo(xPush := xAccept, xValue := GVL_Vision.xVerdictNOK,
       xPop := xBoxAtPusher, xClear := GVL_Vision.xReset);

(* --- Rungs 15-19: decision and counters --- *)
xReject := xBoxAtPusher AND (fbFifo.xOut OR fbFifo.xPopEmpty OR GVL_Vision.xVisionFault);
IF xReject THEN
    xPushing := TRUE;
    GVL_Vision.iCountNOK := GVL_Vision.iCountNOK + 1;
END_IF
IF xBoxAtPusher AND NOT xReject THEN
    GVL_Vision.iCountOK := GVL_Vision.iCountOK + 1;
END_IF
IF xBoxAtPusher AND fbFifo.xPopEmpty THEN
    GVL_Vision.iCountFailSafe := GVL_Vision.iCountFailSafe + 1;
END_IF

(* --- Rungs 20-22: pusher cycle and main conveyor --- *)
IF GVL_IO.Pusher_Front THEN
    xPushing := FALSE;
END_IF
GVL_IO.Pusher_Extend := xPushing;
GVL_IO.Conv_Main := NOT xPushing AND GVL_IO.Pusher_Back;

(* --- Outputs to Python and reset --- *)
GVL_Vision.iQueueLen := fbFifo.iCount;
GVL_Vision.iPending  := iReleasePending;
IF GVL_Vision.xReset THEN
    GVL_Vision.iCountOK       := 0;
    GVL_Vision.iCountNOK      := 0;
    GVL_Vision.iCountFailSafe := 0;
    iReleasePending           := 0;
END_IF
