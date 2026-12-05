(* GVL_IO - the 8 Factory I/O signals, mapped in the Modbus TCP Slave I/O Mapping tab *)
VAR_GLOBAL
    (* Sensors: Factory I/O inputs 0..3 = Modbus discrete inputs 0..3 *)
    S_Gate        : BOOL;   (* end of conveyor 1 *)
    S_Pusher      : BOOL;   (* facing the pusher *)
    Pusher_Front  : BOOL;   (* pusher fully extended *)
    Pusher_Back   : BOOL;   (* pusher fully retracted *)

    (* Actuators: Factory I/O outputs 0..3 = Modbus coils 0..3 *)
    Conv_Entry    : BOOL;   (* conveyor 1, used as the indexing gate *)
    Conv_Main     : BOOL;   (* conveyor 2 *)
    Pusher_Extend : BOOL;   (* reject pusher *)
    Emitter_Emit  : BOOL;   (* Factory I/O Emitter 1 (Emit): 300 ms pulse (TP tpEmit) per accepted verdict *)
END_VAR
