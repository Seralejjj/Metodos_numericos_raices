import numpy as np
import matplotlib.pyplot as plt

# Definir la función del problema 4
def f(x):
    return np.cos(x)**2 - 0.5*x*np.exp(0.3*x) + 5

# Derivada de la función (para Newton-Raphson)
def df(x):
    # Derivada de cos^2(x) = -2*cos(x)*sin(x) = -sin(2x)
    # Derivada de -0.5*x*e^(0.3x) = -0.5*e^(0.3x) - 0.15*x*e^(0.3x)
    term1 = -np.sin(2*x)  # Derivada de cos^2(x)
    term2 = -0.5*np.exp(0.3*x) - 0.15*x*np.exp(0.3*x)  # Derivada de -0.5*x*e^(0.3x)
    return term1 + term2

# 1. MÉTODO DE BISECCIÓN
def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """Método de bisección para encontrar raíces"""
    if f(a) * f(b) >= 0:
        return None, []
    
    iterations = []
    for i in range(max_iter):
        c = (a + b) / 2
        iterations.append((i+1, a, b, c, f(c)))
        
        if abs(f(c)) < tol or (b - a) < tol:
            break
        
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    
    return c, iterations

# 2. MÉTODO DE NEWTON-RAPHSON
def newton_method(f, df, x0, tol=1e-6, max_iter=100):
    """Método de Newton-Raphson para encontrar raíces"""
    x = x0
    iterations = []
    
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        
        if abs(dfx) < 1e-12:
            break
            
        x_new = x - fx / dfx
        iterations.append((i+1, x, fx, dfx, x_new))
        
        if abs(x_new - x) < tol and abs(f(x_new)) < tol:
            x = x_new
            break
            
        x = x_new
    
    return x, iterations

# 3. MÉTODO DE LA SECANTE
def secant_method(f, x0, x1, tol=1e-6, max_iter=100):
    """Método de la secante para encontrar raíces"""
    iterations = []
    
    for i in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x1)
        
        if abs(fx1 - fx0) < 1e-12:
            break
            
        x_new = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        iterations.append((i+1, x0, x1, fx0, fx1, x_new))
        
        if abs(x_new - x1) < tol and abs(f(x_new)) < tol:
            break
            
        x0, x1 = x1, x_new
    
    return x_new, iterations

# ANÁLISIS PRELIMINAR DE LA FUNCIÓN
print("=" * 80)
print("ANALISIS DE LA FUNCION: cos^2(x) - 0.5*x*e^(0.3*x) + 5 = 0")
print("=" * 80)

print("\nCaracteristicas de la funcion:")
print("1. Termino trigonometrico: cos^2(x) - oscila entre 0 y 1")
print("2. Termino exponencial lineal: -0.5*x*e^(0.3*x) - crece negativamente")
print("3. Constante: +5")
print("\nLa funcion es: f(x) = cos^2(x) - 0.5*x*exp(0.3*x) + 5")
print("\nPara x = 0: cos^2(0) - 0 + 5 = 1 + 5 = 6")
print("Para x grande positivo: cos^2(x) oscila, pero el termino exponencial domina")
print("haciendo que f(x) sea negativo para x suficientemente grande")

# Evaluar la función en puntos clave (solo positivos)
print("\nTabla de valores de f(x) para x positivo:")
print("-" * 60)
print(f"{'x':>8} {'f(x)':>15} {'Signo':>10}")
print("-" * 60)

test_points = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10]
for x in test_points:
    fx = f(x)
    sign = "+" if fx > 0 else "-" if fx < 0 else "0"
    print(f"{x:>8} {fx:>15.6f} {sign:>10}")

# Búsqueda de intervalos con cambio de signo (solo x positivo)
print("\n\nBUSQUEDA DE INTERVALOS CON CAMBIO DE SIGNO (x positivo):")
print("-" * 60)

x_min, x_max = 0, 15
n_intervals = 200
x_test = np.linspace(x_min, x_max, n_intervals)
sign_changes = []

for i in range(len(x_test)-1):
    x1, x2 = x_test[i], x_test[i+1]
    f1, f2 = f(x1), f(x2)
    
    if f1 * f2 < 0:
        sign_changes.append((x1, x2, f1, f2))
        print(f"Cambio de signo entre {x1:6.2f} y {x2:6.2f}")
        print(f"  f({x1:.2f}) = {f1:10.6f}, f({x2:.2f}) = {f2:10.6f}")

# RESOLUCIÓN - BUSCAR RAÍCES POSITIVAS
print("\n" + "=" * 80)
print("BUSQUEDA DE RAICES POSITIVAS")
print("=" * 80)

# Lista para almacenar todas las raíces positivas encontradas
positive_roots = []
all_iterations = []

if sign_changes:
    print(f"Se encontraron {len(sign_changes)} intervalo(s) con cambio de signo para x > 0.")
    
    # Usar todos los intervalos encontrados
    intervals_to_use = sign_changes
else:
    print("No se encontraron intervalos con cambio de signo en el rango analizado.")
    print("Ampliando el rango de busqueda...")
    
    # Ampliar rango de búsqueda
    x_min, x_max = 0, 20
    x_test = np.linspace(x_min, x_max, 300)
    sign_changes = []
    
    for i in range(len(x_test)-1):
        x1, x2 = x_test[i], x_test[i+1]
        f1, f2 = f(x1), f(x2)
        
        if f1 * f2 < 0:
            sign_changes.append((x1, x2, f1, f2))
    
    intervals_to_use = sign_changes
    if sign_changes:
        print(f"Ahora se encontraron {len(sign_changes)} intervalo(s) con cambio de signo.")

# Aplicar los tres métodos en cada intervalo
for idx, (a, b, f1, f2) in enumerate(intervals_to_use):
    print(f"\n{'='*60}")
    print(f"RAIZ POSITIVA {idx+1} - Intervalo [{a:.3f}, {b:.3f}]")
    print(f"{'='*60}")
    
    # Método de Bisección
    root_bis, iter_bis = bisection_method(f, a, b)
    if root_bis is not None:
        print(f"\na) METODO DE BISECCION:")
        print(f"   Raiz encontrada: {root_bis:.8f}")
        print(f"   f(raiz) = {f(root_bis):.2e}")
        print(f"   Iteraciones: {len(iter_bis)}")
    else:
        print(f"\na) METODO DE BISECCION: No converge en este intervalo")
    
    # Método de Newton-Raphson (punto inicial = punto medio)
    x0_newton = (a + b) / 2
    root_newton, iter_newton = newton_method(f, df, x0_newton)
    print(f"\nb) METODO DE NEWTON-RAPHSON (x0 = {x0_newton:.3f}):")
    print(f"   Raiz encontrada: {root_newton:.8f}")
    print(f"   f(raiz) = {f(root_newton):.2e}")
    print(f"   Iteraciones: {len(iter_newton)}")
    
    # Método de la Secante
    x0_sec, x1_sec = a, b
    root_sec, iter_sec = secant_method(f, x0_sec, x1_sec)
    print(f"\nc) METODO DE LA SECANTE (x0 = {x0_sec:.3f}, x1 = {x1_sec:.3f}):")
    print(f"   Raiz encontrada: {root_sec:.8f}")
    print(f"   f(raiz) = {f(root_sec):.2e}")
    print(f"   Iteraciones: {len(iter_sec)}")
    
    # Elegir la mejor raíz (promedio de los tres métodos si están cerca)
    roots_in_interval = []
    if root_bis is not None:
        roots_in_interval.append(root_bis)
    roots_in_interval.append(root_newton)
    roots_in_interval.append(root_sec)
    
    # Calcular el promedio si los valores son cercanos
    if len(roots_in_interval) > 0:
        avg_root = np.mean(roots_in_interval)
        # Verificar si es una nueva raíz positiva (no duplicada)
        is_new = True
        for existing_root in positive_roots:
            if abs(avg_root - existing_root) < 0.1:
                is_new = False
                break
        if is_new and avg_root > 0:
            positive_roots.append(avg_root)
            print(f"\nRaiz positiva promedio para este intervalo: {avg_root:.8f}")
    
    # Guardar iteraciones para análisis posterior
    all_iterations.append({
        'interval': (a, b),
        'bisection': iter_bis if root_bis is not None else [],
        'newton': iter_newton,
        'secante': iter_sec
    })

# BÚSQUEDA ADICIONAL DE RAÍCES POSITIVAS
print("\n" + "=" * 80)
print("BUSQUEDA ADICIONAL DE RAICES POSITIVAS")
print("=" * 80)

# Si encontramos pocas raíces, buscar más
if len(positive_roots) < 2:
    print(f"\nSolo se encontraron {len(positive_roots)} raiz(es) positiva(s). Buscando mas...")
    
    # Definir rangos adicionales para buscar (basado en el comportamiento periódico)
    # La función cos^2(x) tiene período pi, así que puede haber múltiples raíces
    additional_ranges = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14)]
    
    for a, b in additional_ranges:
        print(f"\nBuscando en [{a}, {b}]...")
        try:
            root_temp, iter_temp = bisection_method(f, a, b)
            if root_temp is not None:
                # Verificar si es una raíz nueva
                is_new = True
                for existing_root in positive_roots:
                    if abs(root_temp - existing_root) < 0.1:
                        is_new = False
                        break
                if is_new and root_temp > 0:
                    positive_roots.append(root_temp)
                    print(f"  Nueva raiz positiva encontrada: {root_temp:.8f}")
                    print(f"  f(raiz) = {f(root_temp):.2e}")
                    
                    # Aplicar Newton y Secante también
                    x0_newton = (a + b) / 2
                    root_newton_temp, _ = newton_method(f, df, x0_newton)
                    root_sec_temp, _ = secant_method(f, a, b)
                    
                    print(f"  Newton: {root_newton_temp:.8f}")
                    print(f"  Secante: {root_sec_temp:.8f}")
        except:
            continue

# Si aún no tenemos suficientes raíces, usar Newton con diferentes puntos iniciales
if len(positive_roots) < 3:
    print("\n\nUsando Newton-Raphson con diferentes puntos iniciales positivos...")
    initial_guesses = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    
    for guess in initial_guesses:
        print(f"\nProbando Newton con x0 = {guess}:")
        try:
            root_newton_temp, _ = newton_method(f, df, guess)
            # Verificar si es una nueva raíz positiva
            if root_newton_temp > 0:
                is_new = True
                for existing_root in positive_roots:
                    if abs(root_newton_temp - existing_root) < 0.1:
                        is_new = False
                        break
                if is_new:
                    positive_roots.append(root_newton_temp)
                    print(f"  Nueva raiz positiva encontrada: {root_newton_temp:.8f}")
                    print(f"  f(raiz) = {f(root_newton_temp):.2e}")
        except:
            continue

# ORDENAR Y MOSTRAR LAS RAÍCES POSITIVAS ENCONTRADAS
positive_roots.sort()
print("\n" + "=" * 80)
print("RESUMEN DE RAICES POSITIVAS ENCONTRADAS")
print("=" * 80)

if positive_roots:
    print(f"\nSe encontraron {len(positive_roots)} raices positiva(s):")
    for i, root in enumerate(positive_roots, 1):
        print(f"\nRaiz positiva {i}: x = {root:.8f}")
        print(f"  f(x) = {f(root):.10f}")
        print(f"  Verificacion: cos^2({root:.3f}) - 0.5*{root:.3f}*e^(0.3*{root:.3f}) + 5 = {f(root):.10f}")
else:
    print("\nNo se encontraron raices positivas.")

# ANÁLISIS DEL COMPORTAMIENTO DE LA FUNCIÓN
print("\n" + "=" * 80)
print("ANALISIS DEL COMPORTAMIENTO DE LA FUNCION")
print("=" * 80)

print("\nLa funcion f(x) = cos^2(x) - 0.5*x*e^(0.3*x) + 5 tiene:")
print("1. Componente periodica: cos^2(x) oscila entre 0 y 1 con periodo pi (aproximadamente 3.1416)")
print("2. Componente exponencial: -0.5*x*e^(0.3*x) crece negativamente")
print("3. Desplazamiento vertical: +5")
print("\nPara x grande, el termino exponencial domina, haciendo f(x) negativo.")
print("Por lo tanto, las raices positivas ocurren donde el cos^2(x) compensa")
print("el termino exponencial negativo mas la constante 5.")

# GRÁFICA DE LA FUNCIÓN
print("\n" + "=" * 80)
print("GRAFICA DE LA FUNCION")
print("=" * 80)

# Crear datos para la gráfica
x_vals = np.linspace(0, 15, 1000)
y_vals = f(x_vals)

# Crear la figura
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Gráfica 1: Función completa
ax1 = axes[0, 0]
ax1.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x) = cos^2(x) - 0.5*x*e^(0.3*x) + 5')
ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('x')
ax1.set_ylabel('f(x)')
ax1.set_title('Funcion completa (x positivo)')
ax1.legend()
ax1.set_xlim([0, 15])
ax1.set_ylim([-10, 10])

# Marcar las raíces positivas encontradas
if positive_roots:
    colors = ['red', 'green', 'blue', 'orange', 'purple']
    for i, root in enumerate(positive_roots):
        if i < len(colors):
            ax1.plot(root, 0, 'o', markersize=10, color=colors[i], label=f'Raiz {i+1}: x={root:.3f}')
            ax1.plot([root, root], [0, f(root)], '--', color=colors[i], alpha=0.5)

# Gráfica 2: Función y sus componentes
ax2 = axes[0, 1]
x_vals_comp = np.linspace(0, 10, 500)
y_cos2 = np.cos(x_vals_comp)**2
y_exp = -0.5*x_vals_comp*np.exp(0.3*x_vals_comp)
y_total = f(x_vals_comp)

ax2.plot(x_vals_comp, y_cos2, 'g-', linewidth=1.5, label='cos^2(x)')
ax2.plot(x_vals_comp, y_exp, 'r-', linewidth=1.5, label='-0.5*x*e^(0.3*x)')
ax2.plot(x_vals_comp, y_total, 'b-', linewidth=2, label='f(x) total')
ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('x')
ax2.set_ylabel('Valor')
ax2.set_title('Componentes de la funcion')
ax2.legend()
ax2.set_xlim([0, 10])
ax2.set_ylim([-15, 10])

# Gráfica 3: Zoom cerca de las primeras raíces (si existen)
ax3 = axes[1, 0]
if positive_roots:
    # Tomar las primeras 2 raíces para zoom
    for i, root in enumerate(positive_roots[:2]):
        zoom_range = 1.0
        x_zoom = np.linspace(root - zoom_range, root + zoom_range, 500)
        y_zoom = f(x_zoom)
        
        ax3.plot(x_zoom, y_zoom, 'b-', linewidth=2, label=f'Raiz {i+1}: x={root:.3f}')
        ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        
        # Marcar la raíz
        ax3.plot(root, 0, 'o', markersize=10, color='red' if i == 0 else 'green')
        ax3.plot(root, f(root), 'o', markersize=8, color='blue')
    
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel('x')
    ax3.set_ylabel('f(x)')
    ax3.set_title('Zoom cerca de las primeras raices')
    ax3.legend()
    ax3.set_ylim([-2, 2])
else:
    # Si no hay raíces, mostrar comportamiento inicial
    x_small = np.linspace(0, 5, 500)
    y_small = f(x_small)
    
    ax3.plot(x_small, y_small, 'b-', linewidth=2)
    ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel('x')
    ax3.set_ylabel('f(x)')
    ax3.set_title('Comportamiento para x pequeño')
    ax3.set_ylim([-5, 10])

# Gráfica 4: Derivada de la función
ax4 = axes[1, 1]
x_vals_deriv = np.linspace(0, 10, 500)
y_vals_f = f(x_vals_deriv)
y_vals_df = df(x_vals_deriv)

ax4.plot(x_vals_deriv, y_vals_f, 'b-', linewidth=2, label='f(x)')
ax4.plot(x_vals_deriv, y_vals_df, 'r-', linewidth=2, label='df(x)')
ax4.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax4.grid(True, alpha=0.3)
ax4.set_xlabel('x')
ax4.set_ylabel('Valor')
ax4.set_title('Funcion y su derivada')
ax4.legend()
ax4.set_xlim([0, 10])
ax4.set_ylim([-20, 10])

plt.tight_layout()
plt.show()

# ANÁLISIS DETALLADO DE CADA RAÍZ POSITIVA
if positive_roots:
    print("\n" + "=" * 80)
    print("ANALISIS DETALLADO DE CADA RAIZ POSITIVA")
    print("=" * 80)
    
    for i, root in enumerate(positive_roots, 1):
        print(f"\n{'='*60}")
        print(f"RAIZ POSITIVA {i}: x = {root:.8f}")
        print(f"{'='*60}")
        
        print(f"\nVerificacion numerica:")
        print(f"f({root:.8f}) = {f(root):.10f}")
        
        print(f"\nCalculo paso a paso:")
        print(f"cos({root:.6f}) = {np.cos(root):.6f}")
        print(f"cos^2({root:.6f}) = {np.cos(root)**2:.6f}")
        print(f"e^(0.3*{root:.6f}) = {np.exp(0.3*root):.6f}")
        print(f"0.5*x*e^(0.3*x) = {0.5*root*np.exp(0.3*root):.6f}")
        print(f"\nTotal: {np.cos(root)**2:.6f} - {0.5*root*np.exp(0.3*root):.6f} + 5 = {f(root):.10f}")
        
        print(f"\nDerivada en la raiz:")
        print(f"df({root:.8f}) = {df(root):.8f}")
        
        # Análisis de estabilidad
        if abs(df(root)) < 0.1:
            print("NOTA: Derivada cercana a cero - posible raiz multiple")
        else:
            print("Derivada significativamente diferente de cero - raiz simple")
        
        # Determinar si la función cruza de positivo a negativo o viceversa
        eps = 0.01
        f_left = f(root - eps)
        f_right = f(root + eps)
        
        if f_left > 0 and f_right < 0:
            print("La funcion cruza de positiva a negativa (raiz simple descendente)")
        elif f_left < 0 and f_right > 0:
            print("La funcion cruza de negativa a positiva (raiz simple ascendente)")
        else:
            print("La funcion no cruza claramente el eje (posible raiz multiple)")

# COMPARACIÓN DE MÉTODOS
print("\n" + "=" * 80)
print("COMPARACION DE METODOS NUMERICOS")
print("=" * 80)

if all_iterations:
    print("\nResumen de iteraciones por metodo:")
    print("-" * 60)
    print(f"{'Intervalo':<20} {'Biseccion':<12} {'Newton':<12} {'Secante':<12}")
    print("-" * 60)
    
    for i, iter_data in enumerate(all_iterations):
        a, b = iter_data['interval']
        bis_iter = len(iter_data['bisection']) if iter_data['bisection'] else 0
        new_iter = len(iter_data['newton'])
        sec_iter = len(iter_data['secante'])
        
        print(f"[{a:.2f}, {b:.2f}]:    {bis_iter:<12} {new_iter:<12} {sec_iter:<12}")

print("\nConclusiones sobre los metodos para esta funcion:")
print("1. Biseccion: Funciona bien cuando se identifican intervalos con cambio de signo")
print("2. Newton-Raphson: Puede ser sensible al punto inicial debido a la derivada")
print("3. Secante: Buena alternativa cuando la derivada es complicada")

# ANÁLISIS ESPECIAL DE LA FUNCIÓN
print("\n" + "=" * 80)
print("ANALISIS ESPECIAL DE LA FUNCION")
print("=" * 80)

print("\nPropiedades importantes de f(x) = cos^2(x) - 0.5*x*e^(0.3*x) + 5:")
print("1. f(0) = cos^2(0) - 0 + 5 = 1 + 5 = 6 > 0")
print("2. Para x -> infinito, f(x) -> -infinito (domina el termino exponencial)")
print("3. La funcion oscila debido a cos^2(x) con periodo pi (aproximadamente 3.1416)")
print("4. La amplitud de las oscilaciones disminuye debido al termino exponencial")
print("5. Por el teorema del valor intermedio, debe haber al menos una raiz positiva")

print("\nEstimacion del numero de raices positivas:")
print("El termino cos^2(x) oscila entre 0 y 1.")
print("El termino -0.5*x*e^(0.3*x) es monotono decreciente.")
print("La combinacion produce una funcion que cruza el eje varias veces")
print("antes de que el termino exponencial domine completamente.")

# CONCLUSIÓN FINAL
print("\n" + "=" * 80)
print("CONCLUSION FINAL - EJERCICIO 4")
print("=" * 80)

print("\nEcuacion: cos^2(x) - 0.5*x*e^(0.3*x) + 5 = 0")

if positive_roots:
    print(f"\nSe encontraron {len(positive_roots)} raices positiva(s):")
    for i, root in enumerate(positive_roots, 1):
        print(f"Raiz positiva {i}: x = {root:.8f}")
        print(f"  f(x) = {f(root):.10f}")
    
    print("\nVerificacion de las raices:")
    for i, root in enumerate(positive_roots, 1):
        print(f"Raiz {i}: cos^2({root:.3f}) - 0.5*{root:.3f}*e^(0.3*{root:.3f}) + 5 = {f(root):.10f}")
    
    print("\nObservaciones:")
    print("1. Las raices estan aproximadamente espaciadas por pi (3.1416) debido a la periodicidad")
    print("   del termino cos^2(x)")
    print("2. A medida que x aumenta, las raices se hacen mas grandes porque")
    print("   el termino exponencial requiere valores mayores de cos^2(x) para compensar")
    print("3. Eventualmente, para x suficientemente grande, no habra mas raices")
    print("   porque el termino exponencial negativo domina completamente")
    
    # Verificar espaciamiento aproximado
    if len(positive_roots) >= 2:
        print("\nEspaciamiento entre raices consecutivas:")
        for i in range(len(positive_roots)-1):
            spacing = positive_roots[i+1] - positive_roots[i]
            print(f"  Entre raiz {i+1} y {i+2}: {spacing:.3f} (pi ≈ 3.142)")
else:
    print("\nNo se encontraron raices positivas en el rango analizado.")
    print("Posibles razones:")
    print("1. La funcion puede ser siempre positiva")
    print("2. Las raices pueden estar fuera del rango de busqueda")
    print("3. La precision de los metodos puede ser insuficiente")

print("\n" + "=" * 80)
print("FIN DEL ANALISIS - EJERCICIO 4")
print("=" * 80)

# TABLAS DE ITERACIONES DETALLADAS
if positive_roots and all_iterations:
    print("\n" + "=" * 80)
    print("TABLAS DE ITERACIONES DETALLADAS")
    print("=" * 80)
    
    # Mostrar tablas solo para las primeras 3 raíces
    for idx in range(min(3, len(positive_roots))):
        if idx < len(all_iterations):
            print(f"\n{'='*60}")
            print(f"TABLAS PARA RAIZ {idx+1} (x = {positive_roots[idx]:.6f})")
            print(f"{'='*60}")
            
            iter_data = all_iterations[idx]
            
            # Tabla de Bisección
            if iter_data['bisection'] and len(iter_data['bisection']) > 0:
                print("\nMETODO DE BISECCION (primeras 5 iteraciones):")
                print("-" * 70)
                print(f"{'Iter':<6} {'a':<12} {'b':<12} {'c':<12} {'f(c)':<15}")
                print("-" * 70)
                for i, (iter_num, a, b, c, fc) in enumerate(iter_data['bisection'][:5]):
                    print(f"{iter_num:<6} {a:<12.8f} {b:<12.8f} {c:<12.8f} {fc:<15.6e}")
                if len(iter_data['bisection']) > 5:
                    print(f"... y {len(iter_data['bisection'])-5} iteraciones mas")
            
            # Tabla de Newton-Raphson
            if iter_data['newton']:
                print("\nMETODO DE NEWTON-RAPHSON (primeras 5 iteraciones):")
                print("-" * 70)
                print(f"{'Iter':<6} {'x_n':<12} {'f(x_n)':<15} {'df(x_n)':<15} {'x_n+1':<12}")
                print("-" * 70)
                for i, (iter_num, xn, fxn, dfxn, xn1) in enumerate(iter_data['newton'][:5]):
                    print(f"{iter_num:<6} {xn:<12.8f} {fxn:<15.6e} {dfxn:<15.6e} {xn1:<12.8f}")
                if len(iter_data['newton']) > 5:
                    print(f"... y {len(iter_data['newton'])-5} iteraciones mas")
            
            # Tabla de Secante
            if iter_data['secante']:
                print("\nMETODO DE LA SECANTE (primeras 5 iteraciones):")
                print("-" * 85)
                print(f"{'Iter':<6} {'x_n-1':<12} {'x_n':<12} {'f(x_n-1)':<15} {'f(x_n)':<15} {'x_n+1':<12}")
                print("-" * 85)
                for i, (iter_num, x0, x1, fx0, fx1, x_new) in enumerate(iter_data['secante'][:5]):
                    print(f"{iter_num:<6} {x0:<12.8f} {x1:<12.8f} {fx0:<15.6e} {fx1:<15.6e} {x_new:<12.8f}")
                if len(iter_data['secante']) > 5:
                    print(f"... y {len(iter_data['secante'])-5} iteraciones mas")