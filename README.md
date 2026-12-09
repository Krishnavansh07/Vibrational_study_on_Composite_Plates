# Vibrational_study_on_Composite_Plates
1. Vibration Analysis of a Damaged Composite Panel

Idea: Damage inside a composite (matrix cracks, delamination) is hard to see, but it makes the material less stiff, and that lowers the panel's natural frequencies. This project studies that effect on flat and curved panels, then checks how safe a damaged panel is under cabin pressure at different flight altitudes.

What was done
Modelled flat and curved laminates (carbon, glass and banana fibre) in ANSYS ACP and compared layups using modal and harmonic response analysis.
Represented damage with the CODAM continuum damage model, which reduces stiffness as damage increases.
Checked ply failure with the Hashin failure criteria at each damage level.
Wrote an altitude algorithm that converts flight altitude to pressure on the panel (cabin pressure minus outside air pressure) and finds the highest altitude where the damaged panel stays safe.
Made CFRP panels by hand lay-up and measured natural frequency with an Arduino and piezo sensor (FFT in MATLAB).
