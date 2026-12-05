(* ===== DECLARATION PART (top of the editor) ===== *)
FUNCTION_BLOCK FB_FifoBool
VAR_INPUT
    xPush  : BOOL;   (* one-scan pulse: store xValue at the end *)
    xValue : BOOL;   (* TRUE = NOK *)
    xPop   : BOOL;   (* one-scan pulse: take the oldest verdict out *)
    xClear : BOOL;   (* empty the queue *)
END_VAR
VAR_OUTPUT
    xOut      : BOOL;  (* verdict just taken out (valid in the scan of the pop) *)
    xPopEmpty : BOOL;  (* TRUE for one scan when a pop found the queue empty *)
    xFull     : BOOL;
    iCount    : INT;
END_VAR
VAR
    aBuf  : ARRAY[0..15] OF BOOL;
    iHead : INT;     (* next slot to read *)
    iTail : INT;     (* next slot to write *)
END_VAR

(* ===== IMPLEMENTATION PART (bottom of the editor) ===== *)
xPopEmpty := FALSE;

IF xClear THEN
    iHead  := 0;
    iTail  := 0;
    iCount := 0;
    xOut   := FALSE;
END_IF

(* Pop before push, so a full queue can still accept a push in the same scan *)
IF xPop THEN
    IF iCount > 0 THEN
        xOut   := aBuf[iHead];
        iHead  := (iHead + 1) MOD 16;
        iCount := iCount - 1;
    ELSE
        xOut      := TRUE;   (* no verdict = treat as NOK (fail-safe) *)
        xPopEmpty := TRUE;
    END_IF
END_IF

IF xPush AND iCount < 16 THEN
    aBuf[iTail] := xValue;
    iTail  := (iTail + 1) MOD 16;
    iCount := iCount + 1;
END_IF

xFull := iCount >= 16;
