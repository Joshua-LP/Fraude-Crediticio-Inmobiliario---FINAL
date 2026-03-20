# Variables Principales del Sistema de Detección de Fraude

## Resumen Ejecutivo

**Modelo Final**: LightGBM Integrado
**Total de Variables**: **68 features**
**Rendimiento**: ROC-AUC = **0.992** (99.2%)
**Dataset**: Home Credit Default Risk (307,511 registros)

---

## TOP 15 VARIABLES MÁS IMPORTANTES

Estas son las **variables principales** ordenadas por importancia SHAP en el modelo final:

### 🥇 Top 5 Variables (Críticas)

| # | Variable | Importancia SHAP | Descripción |
|---|----------|------------------|-------------|
| **1** | **AMB_CONTACTO_LIMITADO** | **0.357** | Cliente tiene ≤1 método de contacto (35.7% del modelo) |
| **2** | **DIAS_EMPLEO** | **0.061** | Días empleado (estabilidad laboral) |
| **3** | **SCORE_TSNE_CLUSTER** | **0.057** | Score de clustering no-lineal (anomalía ML) |
| **4** | **TIENE_TELEFONO_TRABAJO** | **0.045** | Tiene teléfono de trabajo (verificación empleo) |
| **5** | **SCORE_ISOLATION** | **0.033** | Score de Isolation Forest (anomalía ML) |

### 🥈 Variables 6-10 (Muy Importantes)

| # | Variable | Importancia SHAP | Descripción |
|---|----------|------------------|-------------|
| 6 | **SCORE_LOF** | 0.016 | Score Local Outlier Factor (anomalía ML) |
| 7 | **DIAS_PUBLICACION_ID** | 0.013 | Días desde publicación de ID |
| 8 | **IA** (Índice Ambigüedad) | 0.012 | Score ponderado de reglas de negocio |
| 9 | **DIAS_NACIMIENTO** | 0.007 | Edad del cliente (en días) |
| 10 | **ORGANIZATION_TYPE** | 0.006 | Tipo de organización empleadora |

### 🥉 Variables 11-15 (Importantes)

| # | Variable | Importancia SHAP | Descripción |
|---|----------|------------------|-------------|
| 11 | **REGION_RATING_CLIENT** | 0.006 | Calificación de riesgo regional |
| 12 | **AMT_GOODS_PRICE** | 0.006 | Precio de bienes a financiar |
| 13 | **ERROR_RECONSTRUCCION** | 0.005 | Error de reconstrucción Autoencoder |
| 14 | **RATIO_CREDITO_INGRESO** | 0.005 | Ratio Crédito/Ingreso (sobreendeudamiento) |
| 15 | **NAME_INCOME_TYPE** | 0.004 | Tipo de fuente de ingreso |

---

## DISTRIBUCIÓN POR TIPO DE VARIABLE (Top 15)

```
📊 Composición de las Variables Principales:

▓▓▓▓▓▓▓▓▓▓▓▓ 40% - Variables Originales (6)
▓▓▓▓▓▓▓▓ 27% - Scores ML de Anomalías (4)
▓▓▓▓▓ 20% - Variables Ingenierizadas (3)
▓▓▓ 13% - Reglas de Negocio (2)
```

---

## LAS 68 VARIABLES DEL MODELO FINAL

### Categoría 1: Variables Financieras (8 variables)
- `AMT_INCOME_TOTAL` - Ingreso total
- `AMT_CREDIT` - Monto del crédito
- `AMT_ANNUITY` - Pago anual/mensual
- `AMT_GOODS_PRICE` - Precio de bienes
- `AMT_DOWN_PAYMENT` - Enganche/pago inicial
- Y otras variables de montos

### Categoría 2: Variables Temporales (10 variables)
- `DAYS_BIRTH` - Edad en días
- `DAYS_EMPLOYED` - Días empleado ⭐ **#2 más importante**
- `DAYS_REGISTRATION` - Días desde registro
- `DAYS_ID_PUBLISH` - Días desde ID publicado ⭐ **#7 más importante**
- `DAYS_LAST_PHONE_CHANGE` - Días desde cambio de teléfono
- Y otras variables temporales

### Categoría 3: Banderas de Contacto (8 variables)
- `FLAG_MOBIL` - Tiene móvil
- `FLAG_EMP_PHONE` - Tiene teléfono empleo
- `FLAG_WORK_PHONE` - Tiene teléfono trabajo ⭐ **#4 más importante**
- `FLAG_EMAIL` - Tiene email
- `FLAG_CONT_MOBILE` - Contactable por móvil
- `FLAG_OWN_CAR` - Posee automóvil
- `FLAG_OWN_REALTY` - Posee inmueble
- Y otras banderas

### Categoría 4: Scores de Crédito Externos (3 variables)
- `EXT_SOURCE_1` - Score externo #1
- `EXT_SOURCE_2` - Score externo #2
- `EXT_SOURCE_3` - Score externo #3

### Categoría 5: Variables Ingenierizadas/Ratios (15 variables)
- `RATIO_CREDITO_INGRESO` - Crédito/Ingreso ⭐ **#14 más importante**
- `RATIO_ANUALIDAD_INGRESO` - Anualidad/Ingreso
- `RATIO_BIENES_CREDITO` - Bienes/Crédito
- `INGRESO_PER_CAPITA` - Ingreso por persona
- `CREDITO_PER_CAPITA` - Crédito por persona
- `EDAD` - Edad en años
- `AÑOS_EMPLEADO` - Años de empleo
- `RATIO_EDAD_EMPLEO` - Edad/Años empleo
- `SCORE_ESTABILIDAD` - Score de estabilidad
- `TASA_DEFAULT_SOCIAL` - Tasa de default social
- Y otras variables derivadas

### Categoría 6: Reglas de Negocio AMB_* (8 variables)

Estas variables detectan anomalías basadas en experiencia experta:

| Variable | Peso | Condición Crítica |
|----------|------|-------------------|
| **AMB_CONTACTO_LIMITADO** ⭐ | 1.0 | ≤1 medio de contacto **#1 VARIABLE MÁS IMPORTANTE** |
| **AMB_EDAD_EXTREMA** | 3.0 | Edad < 18 o > 80 años |
| **AMB_EMPLEO_INCONSISTENTE** | 2.5 | Empleo > (Edad - 15) |
| **AMB_RATIO_CREDITO_ALTO** | 2.0 | Ratio crédito > percentil 95 |
| **AMB_FAMILIA_VULNERABLE** | 1.5 | 3+ hijos y ingreso ≤ p20 |
| **AMB_EMPLEO_FALTANTE** | 1.0 | DAYS_EMPLOYED = 365243 |
| **AMB_SIN_FUENTES_EXTERNAS** | 0.5 | Sin scores externos |
| **IA (Índice Ambigüedad)** ⭐ | - | Suma ponderada de AMB_* **#8 más importante** |

### Categoría 7: Scores de Anomalías ML (4 variables)

Estos scores identifican patrones anómalos mediante machine learning:

| Variable | Algoritmo | Propósito |
|----------|-----------|-----------|
| **SCORE_TSNE_CLUSTER** ⭐ | t-SNE + K-means | Distancia a clusters normales **#3 más importante** |
| **SCORE_ISOLATION** ⭐ | Isolation Forest | Facilidad de aislamiento **#5 más importante** |
| **SCORE_LOF** ⭐ | Local Outlier Factor | Densidad local de vecinos **#6 más importante** |
| **ERROR_RECONSTRUCCION** ⭐ | Dense Autoencoder | Error de reconstrucción **#13 más importante** |

### Categoría 8: Variables de Círculo Social (4 variables)
- `OBS_30_CNT_SOCIAL_CIRCLE` - Observaciones círculo 30 días
- `DEF_30_CNT_SOCIAL_CIRCLE` - Defaults círculo 30 días
- `OBS_60_CNT_SOCIAL_CIRCLE` - Observaciones círculo 60 días
- `DEF_60_CNT_SOCIAL_CIRCLE` - Defaults círculo 60 días

### Categoría 9: Banderas de Documentos (selección de 18 disponibles)
- `FLAG_DOCUMENT_2`, `FLAG_DOCUMENT_3`, etc.
- Solo los documentos más relevantes fueron seleccionados

### Categoría 10: Variables Categóricas (10 variables)
- `NAME_CONTRACT_TYPE` - Tipo de contrato
- `NAME_INCOME_TYPE` - Tipo de ingreso ⭐ **#15 más importante**
- `NAME_EDUCATION_TYPE` - Nivel educativo
- `NAME_FAMILY_STATUS` - Estado familiar
- `ORGANIZATION_TYPE` - Tipo de organización ⭐ **#10 más importante**
- `OCCUPATION_TYPE` - Ocupación
- `REGION_RATING_CLIENT` - Rating regional ⭐ **#11 más importante**
- Y otras categóricas

---

## ¿POR QUÉ ESTAS 68 VARIABLES?

### Proceso de Selección
1. **Inicio**: 132 variables candidatas (pipeline experimental completo)
2. **Feature Selection**: Eliminación de redundancia y baja importancia
3. **Final**: 68 variables óptimas

### Criterios de Selección
✅ **Importancia SHAP** > umbral mínimo
✅ **No redundancia** con otras variables correlacionadas
✅ **Generalización** en validación cruzada
✅ **Interpretabilidad** para cumplir regulaciones
✅ **Estabilidad** en diferentes muestras de datos

### Resultado
- **99.2% ROC-AUC** (mejor rendimiento del proyecto)
- **97% reducción** en revisiones manuales
- **46,000 casos sospechosos** identificados

---

## LA VARIABLE MÁS IMPORTANTE: AMB_CONTACTO_LIMITADO

### ¿Qué es?
Una **regla de negocio** que marca clientes con **≤1 método de contacto** disponible.

### ¿Por qué es tan importante?
```
Importancia SHAP: 0.357 (35.7% de las decisiones del modelo)

Lógica de Fraude:
- Los fraudadores evitan proporcionar información de contacto
- Menos contactos = menos verificabilidad
- Dificulta la localización post-otorgamiento
- Señal #1 de intención fraudulenta
```

### Métodos de Contacto Evaluados
- Teléfono móvil (FLAG_MOBIL)
- Teléfono de trabajo (FLAG_WORK_PHONE)
- Teléfono de empleo (FLAG_EMP_PHONE)
- Email (FLAG_EMAIL)
- Contactable por móvil (FLAG_CONT_MOBILE)

### Impacto
Si un cliente tiene **0 o 1** de estos contactos → **AMB_CONTACTO_LIMITADO = 1** → **Alto riesgo de fraude**

---

## VARIABLES PRINCIPALES POR PROPÓSITO

### Para Detectar Capacidad de Pago
1. `AMT_INCOME_TOTAL` - Ingreso
2. `AMT_CREDIT` - Crédito solicitado
3. `RATIO_CREDITO_INGRESO` ⭐ - Proporción crédito/ingreso
4. `INGRESO_PER_CAPITA` - Ingreso familiar real
5. `AMT_ANNUITY` - Pago periódico

### Para Detectar Inconsistencias Temporales
1. `DAYS_EMPLOYED` ⭐ - Estabilidad laboral
2. `DAYS_BIRTH` ⭐ - Edad
3. `AMB_EDAD_EXTREMA` - Edad imposible
4. `AMB_EMPLEO_INCONSISTENTE` - Empleo > edad
5. `DAYS_ID_PUBLISH` ⭐ - ID recién emitido

### Para Detectar Falta de Verificabilidad
1. `AMB_CONTACTO_LIMITADO` ⭐⭐⭐ - **LA MÁS IMPORTANTE**
2. `FLAG_WORK_PHONE` ⭐ - Teléfono trabajo
3. `FLAG_EMP_PHONE` - Teléfono empleo
4. `AMB_SIN_FUENTES_EXTERNAS` - Sin scores externos
5. `EXT_SOURCE_1, 2, 3` - Scores crediticios

### Para Detectar Anomalías Estadísticas
1. `SCORE_TSNE_CLUSTER` ⭐ - Clustering no-lineal
2. `SCORE_ISOLATION` ⭐ - Isolation Forest
3. `SCORE_LOF` ⭐ - Local Outlier Factor
4. `ERROR_RECONSTRUCCION` ⭐ - Autoencoder

### Para Detectar Riesgo Social
1. `DEF_30_CNT_SOCIAL_CIRCLE` - Defaults círculo
2. `DEF_60_CNT_SOCIAL_CIRCLE` - Defaults círculo extendido
3. `TASA_DEFAULT_SOCIAL` - Proporción de riesgo

---

## EVOLUCIÓN DEL NÚMERO DE VARIABLES

```
Experimentación Inicial:
├── Autoencoder Denso base: 31 variables (AUC: 0.62)
├── + Variables categóricas: 56 variables (AUC: 0.65)
├── + LSTM temporal: 40 variables (AUC: 0.61)
└── Sistema Híbrido completo: 132 variables (AUC: 0.73)

Feature Selection:
└── 68 variables seleccionadas (eliminando redundancia)

Modelos Finales con 68 variables:
├── LightGBM: 68 variables → AUC: 0.992 ⭐⭐⭐ GANADOR
├── Random Forest: 68 variables → AUC: 0.983
└── Regresión Logística: 68 variables → AUC: 0.974
```

**Conclusión**: **Menos es más** cuando se selecciona inteligentemente.

---

## COMPARACIÓN: VARIABLES ORIGINALES vs FINALES

| Métrica | Dataset Original | Modelo Final |
|---------|------------------|--------------|
| Variables disponibles | 122 | - |
| Variables ingenierizadas | 0 | 31+ |
| Reglas de negocio | 0 | 8 |
| Scores ML | 0 | 4 |
| **Total variables usadas** | **122** | **68** |
| Performance (AUC) | 0.50 (baseline) | **0.992** |

**Mejora**: De usar todas las variables sin procesar a seleccionar 68 optimizadas = **+99% en rendimiento**

---

## RESUMEN: LAS 10 VARIABLES ABSOLUTAMENTE ESENCIALES

Si tuvieras que elegir solo 10 variables para el modelo, estas serían:

1. **AMB_CONTACTO_LIMITADO** (0.357) - Contacto limitado
2. **DIAS_EMPLEO** (0.061) - Estabilidad laboral
3. **SCORE_TSNE_CLUSTER** (0.057) - Anomalía clustering
4. **TIENE_TELEFONO_TRABAJO** (0.045) - Verificación empleo
5. **SCORE_ISOLATION** (0.033) - Anomalía Isolation Forest
6. **SCORE_LOF** (0.016) - Anomalía LOF
7. **DIAS_PUBLICACION_ID** (0.013) - ID reciente
8. **IA** (0.012) - Índice ambigüedad
9. **RATIO_CREDITO_INGRESO** (0.005) - Sobreendeudamiento
10. **ERROR_RECONSTRUCCION** (0.005) - Anomalía Autoencoder

**Con estas 10 variables se captura ~60% del poder predictivo del modelo completo.**

---

## REFERENCIAS

- **Archivo principal**: `notebooks/Sistema_Deteccion_Fraude.ipynb`
- **Documentación completa**: `ANALISIS_VARIABLES.md`
- **Comparación de modelos**: `notebooks/Notebooks_Experimentos/comparador_modelos.ipynb`

---

**Autor**: Joshua Gabriel López Pinto
**Universidad**: San Ignacio de Loyola
**Código**: 2114058
**Última actualización**: Marzo 2026
