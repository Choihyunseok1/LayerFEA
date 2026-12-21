; Synthetic parser test only. NOT a print job. No machine setup.
; filament_type = synthetic
; nozzle_diameter = 0.4
; Z_HEIGHT: 0.2
; LAYER_HEIGHT: 0.2
; OBJECT_ID: 1
; FEATURE: Outer wall
; LINE_WIDTH: 0.5
G90
M83
G0 X0 Y0.25
G1 X4 E0.16
G0 Y0.75
G1 X0 E0.16
G0 Y1.25
G1 X4 E0.16
G0 Y1.75
G1 X0 E0.16
; Z_HEIGHT: 0.4
; LAYER_HEIGHT: 0.2
; FEATURE: Inner wall
G0 X0 Y0.25
G1 X4 E0.16
G0 Y0.75
G1 X0 E0.16
G0 Y1.25
G1 X4 E0.16
G0 Y1.75
G1 X0 E0.16
; FEATURE: Support interface
G0 X10 Y10
G1 X50 E1
; Z_HEIGHT: 0.6
; LAYER_HEIGHT: 0.2
; FEATURE: Top surface
G0 X0 Y0.25
G1 X4 E0.16
G0 Y0.75
G1 X0 E0.16
G0 Y1.25
G1 X4 E0.16
G0 Y1.75
G1 X0 E0.16
