# Contexto: qué se probó y qué no funcionó

NRMSE / XSIM. Casi todo es un sujeto y una semilla. Actualizado el 29-12-2026.

| Se probó | Qué pasó | Por qué |
|---|---|---|
| Elegir la red por PSNR | en 3D el PSNR sube hasta la época 200 y el QSM empeora desde la 25 (29.26 / 0.819 → 30.69 / 0.808) | se entrena con T1, no con susceptibilidad (hipótesis) |
| Red ciega contra ruido fijo (2D) | no mejora el QSM | — |
| Ruido ciego más amplio (COSMOS / Sim2 lineal, NRMSE) | σ 0.81–42 falla: 37.71 / 42.87; σ 5–50: 27.14 / 34.85; ruido fijo: 27.15 / 33.94 | una sola fuerza no cubre tanto rango (inferencia); el ADMM le muestra a la red σ ≈ 13–37 |
| Ajustar α y s con JFB | diverge con ruido ciego; se usa IFT | JFB está sesgado en s |
| Cubos de borde (30 %, 3D) | 29.50 / 0.817 contra 30.33 / 0.810: no concluyente | la mejora no está en el borde |
| Bilevel 3D largo | saltos del gradiente en las épocas 119, 126, 243 y 257; se recupera solo | causa sin aislar |
| nmAPG sin tope en el ADMM | oscila (28.18 / 0.812 en 63 min) | subproblema no convexo (medido); que sea la causa, hipótesis |
| Tope de 1 paso | en 2D empeora (28.53 / 0.803); en 3D da igual | — |
| Búsqueda de línea con reintentos | hasta 150 por paso, sin ganancia | cerca de converger, el descenso pedido es menor que el redondeo |
| μ₂ = 0.1 fijo | rápido en COSMOS, diverge en Sim2 | depende de W²: por eso `mu2_rule` |
| QSM directo, sin ADMM | 27.94 / 0.825 contra 26.82 / 0.828 | cae en otro punto estacionario |
| TDV 2D en tres ejes | 26.35 / 0.832 contra 26.90 / 0.828, a 2.2 veces el tiempo | ganancia chica |
| In vivo | el ADMM mejora y después empeora con cualquier μ | la forma del error del dato, no el prior; abierto |

El ADMM rápido no está probado in vivo. En Sim2 lineal baja el XSIM de 0.819 a 0.803.
