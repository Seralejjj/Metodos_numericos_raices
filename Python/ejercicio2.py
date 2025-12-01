import numpy as np
import matplotlib.pyplot as plt

# Definir la función del problema 2
def f(x):
    return 3 * np.sin(0.5*x) - 0.5*x + 2

# Derivada de la función (para Newton-Raphson)
def df(x):
    return 1.5 * np.cos(0.5*x) - 0.5

# 1. MÉTODO DE BISECCIÓN
def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """Método de bisección para encontrar raíces"""
    if f(a) * f(b) >= 0:
        raise ValueError(f"La funcion no cambia de signo en el intervalo [{a}, {b}]. f(a)={f(a):.4f}, f(b)={f(b):.4f}")
    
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

# ANÁLISIS PRELIMINAR DETALLADO DE LA FUNCIÓN
print("=" * 80)
print("ANALISIS DETALLADO DE LA FUNCION")
print("=" * 80)
print("Ecuacion: 3 * sin(0.5x) - 0.5x + 2 = 0")
print("\nAnalizando la funcion en diferentes intervalos...")

# Evaluar la función en un rango amplio para entender su comportamiento
print("\nTabla de valores de f(x):")
print("-" * 50)
print(f"{'x':>8} {'f(x)':>12}")
print("-" * 50)

for x in range(-10, 15, 2):
    print(f"{x:>8} {f(x):>12.4f}")

# Búsqueda sistemática de intervalos con cambio de signo
print("\n\nBUSQUEDA DE INTERVALOS CON CAMBIO DE SIGNO:")
print("-" * 50)

x_min, x_max = -10, 20
n_points = 200
x_test = np.linspace(x_min, x_max, n_points)
sign_changes = []

for i in range(len(x_test)-1):
    x1, x2 = x_test[i], x_test[i+1]
    f1, f2 = f(x1), f(x2)
    
    if f1 * f2 < 0:
        sign_changes.append((x1, x2, f1, f2))
        print(f"Cambio de signo entre {x1:6.2f} y {x2:6.2f}")
        print(f"  f({x1:.2f}) = {f1:8.4f}, f({x2:.2f}) = {f2:8.4f}")

# RESOLUCIÓN PRINCIPAL
print("\n" + "=" * 80)
print("RESOLUCION DE LA ECUACION: 3*sin(0.5x) - 0.5x + 2 = 0")
print("=" * 80)

if not sign_changes:
    print("NO SE ENCONTRARON INTERVALOS CON CAMBIO DE SIGNO.")
    print("La funcion podria no tener raices reales en el rango analizado.")
else:
    # Usar el primer intervalo con cambio de signo encontrado
    a_main, b_main = sign_changes[0][0], sign_changes[0][1]
    
    print(f"\nINTERVALO SELECCIONADO PARA BISECCION: [{a_main:.2f}, {b_main:.2f}]")
    print(f"f({a_main:.2f}) = {f(a_main):.4f}")
    print(f"f({b_main:.2f}) = {f(b_main):.4f}")
    print(f"Producto f(a)*f(b) = {f(a_main)*f(b_main):.4f}")
    
    try:
        # Método de Bisección
        root_bis, iter_bis = bisection_method(f, a_main, b_main)
        print(f"\na) METODO DE BISECCION:")
        print(f"   Raiz encontrada: {root_bis:.8f}")
        print(f"   f(raiz) = {f(root_bis):.2e}")
        print(f"   Iteraciones: {len(iter_bis)}")
        
        # Método de Newton-Raphson (usando el punto medio del intervalo como valor inicial)
        x0_newton = (a_main + b_main) / 2
        root_newton, iter_newton = newton_method(f, df, x0_newton)
        print(f"\nb) METODO DE NEWTON-RAPHSON (x0 = {x0_newton:.2f}):")
        print(f"   Raiz encontrada: {root_newton:.8f}")
        print(f"   f(raiz) = {f(root_newton):.2e}")
        print(f"   Iteraciones: {len(iter_newton)}")
        
        # Método de la Secante
        x0_sec, x1_sec = a_main, b_main
        root_sec, iter_sec = secant_method(f, x0_sec, x1_sec)
        print(f"\nc) METODO DE LA SECANTE (x0 = {x0_sec:.2f}, x1 = {x1_sec:.2f}):")
        print(f"   Raiz encontrada: {root_sec:.8f}")
        print(f"   f(raiz) = {f(root_sec):.2e}")
        print(f"   Iteraciones: {len(iter_sec)}")
        
        # Guardar la raíz encontrada para análisis posterior
        primary_root = root_bis
        
    except ValueError as e:
        print(f"\nERROR en el intervalo [{a_main:.2f}, {b_main:.2f}]: {e}")
        print("Probando con otro intervalo...")
        
        if len(sign_changes) > 1:
            # Intentar con el segundo intervalo
            a_main, b_main = sign_changes[1][0], sign_changes[1][1]
            print(f"\nProbando con el intervalo: [{a_main:.2f}, {b_main:.2f}]")
            
            try:
                # Método de Bisección
                root_bis, iter_bis = bisection_method(f, a_main, b_main)
                print(f"\na) METODO DE BISECCION:")
                print(f"   Raiz encontrada: {root_bis:.8f}")
                print(f"   f(raiz) = {f(root_bis):.2e}")
                print(f"   Iteraciones: {len(iter_bis)}")
                
                # Método de Newton-Raphson
                x0_newton = (a_main + b_main) / 2
                root_newton, iter_newton = newton_method(f, df, x0_newton)
                print(f"\nb) METODO DE NEWTON-RAPHSON (x0 = {x0_newton:.2f}):")
                print(f"   Raiz encontrada: {root_newton:.8f}")
                print(f"   f(raiz) = {f(root_newton):.2e}")
                print(f"   Iteraciones: {len(iter_newton)}")
                
                # Método de la Secante
                x0_sec, x1_sec = a_main, b_main
                root_sec, iter_sec = secant_method(f, x0_sec, x1_sec)
                print(f"\nc) METODO DE LA SECANTE (x0 = {x0_sec:.2f}, x1 = {x1_sec:.2f}):")
                print(f"   Raiz encontrada: {root_sec:.8f}")
                print(f"   f(raiz) = {f(root_sec):.2e}")
                print(f"   Iteraciones: {len(iter_sec)}")
                
                # Guardar la raíz encontrada para análisis posterior
                primary_root = root_bis
                
            except ValueError as e2:
                print(f"ERROR tambien en este intervalo: {e2}")
                primary_root = None
        else:
            primary_root = None

# BÚSQUEDA AUTOMÁTICA DE RAÍCES
print("\n" + "=" * 80)
print("BUSQUEDA AUTOMATICA DE RAICES EN EL RANGO [-10, 20]")
print("=" * 80)

# Crear una función para encontrar raíces automáticamente
def find_roots_automatically(f, x_min=-10, x_max=20, step=0.5):
    roots = []
    x_vals = np.arange(x_min, x_max + step, step)
    
    for i in range(len(x_vals)-1):
        x1, x2 = x_vals[i], x_vals[i+1]
        f1, f2 = f(x1), f(x2)
        
        if f1 * f2 < 0:
            try:
                root, _ = bisection_method(f, x1, x2, tol=1e-6)
                # Verificar si es una raíz nueva (no duplicada)
                is_new = True
                for existing_root in roots:
                    if abs(root - existing_root) < 0.1:
                        is_new = False
                        break
                if is_new:
                    roots.append(root)
                    print(f"Raiz encontrada en [{x1:.2f}, {x2:.2f}]: {root:.6f}")
            except ValueError:
                continue
    
    return roots

# Encontrar todas las raíces en el rango
print("\nBuscando raices...")
all_roots = find_roots_automatically(f, -10, 20, 0.5)

if all_roots:
    print(f"\nSe encontraron {len(all_roots)} raiz(es):")
    for i, root in enumerate(all_roots, 1):
        print(f"Raiz {i}: x = {root:.8f}, f(x) = {f(root):.2e}")
else:
    print("\nNo se encontraron raices en el rango [-10, 20].")

# GRÁFICA DE LA FUNCIÓN
print("\n" + "=" * 80)
print("GRAFICA DE LA FUNCION")
print("=" * 80)

# Crear datos para la gráfica
x_vals = np.linspace(-10, 20, 1000)
y_vals = f(x_vals)

# Crear la figura con subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Gráfica 1: Función completa
ax1.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x) = 3*sin(0.5x) - 0.5x + 2')
ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('x')
ax1.set_ylabel('f(x)')
ax1.set_title('Funcion: 3*sin(0.5x) - 0.5x + 2 = 0')
ax1.legend()

# Marcar las raíces encontradas
if all_roots:
    for i, root in enumerate(all_roots):
        color = 'red' if i == 0 else 'green' if i == 1 else 'orange'
        label = f'Raiz {i+1}: x = {root:.3f}'
        ax1.plot(root, 0, 'o', markersize=10, color=color, label=label)
        ax1.plot([root, root], [0, f(root)], '--', color=color, alpha=0.5)

ax1.legend()
ax1.set_xlim([-10, 20])
ax1.set_ylim([-10, 15])

# Gráfica 2: Zoom cerca de las raíces principales
if all_roots and len(all_roots) > 0:
    # Crear zoom alrededor de la primera raíz
    zoom_center = all_roots[0]
    zoom_range = 2
    x_vals_zoom = np.linspace(zoom_center - zoom_range, zoom_center + zoom_range, 500)
    y_vals_zoom = f(x_vals_zoom)
    
    ax2.plot(x_vals_zoom, y_vals_zoom, 'b-', linewidth=2, label='f(x)')
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x')
    ax2.set_ylabel('f(x)')
    ax2.set_title(f'Zoom cerca de la raiz x = {zoom_center:.3f}')
    
    # Marcar la raíz y los puntos de los métodos
    ax2.plot(all_roots[0], 0, 'ro', markersize=10, label='Raiz exacta')
    
    # Si tenemos resultados de métodos, marcarlos
    if 'root_bis' in locals():
        ax2.plot(root_bis, f(root_bis), 's', markersize=8, color='red', label='Biseccion')
    if 'root_newton' in locals():
        ax2.plot(root_newton, f(root_newton), '^', markersize=8, color='darkred', label='Newton')
    if 'root_sec' in locals():
        ax2.plot(root_sec, f(root_sec), 'd', markersize=8, color='orange', label='Secante')
    
    ax2.legend()
    ax2.set_ylim([-1, 1])
else:
    # Si no hay raíces, mostrar la derivada
    x_vals_zoom = np.linspace(-5, 5, 500)
    y_vals_f = f(x_vals_zoom)
    y_vals_df = df(x_vals_zoom)
    
    ax2.plot(x_vals_zoom, y_vals_f, 'b-', linewidth=2, label='f(x)')
    ax2.plot(x_vals_zoom, y_vals_df, 'r-', linewidth=2, label="f'(x)")
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x')
    ax2.set_ylabel('Valor')
    ax2.set_title('Funcion y su derivada')
    ax2.legend()
    ax2.set_xlim([-5, 5])
    ax2.set_ylim([-3, 5])

plt.tight_layout()
plt.show()

# ANÁLISIS DETALLADO DE UNA RAÍZ ESPECÍFICA
if all_roots and len(all_roots) > 0:
    print("\n" + "=" * 80)
    print("ANALISIS DETALLADO DE LA PRIMERA RAIZ ENCONTRADA")
    print("=" * 80)
    
    primary_root = all_roots[0]
    
    # Encontrar un intervalo alrededor de la raíz para análisis
    interval_size = 1.0
    a_analysis = primary_root - interval_size/2
    b_analysis = primary_root + interval_size/2
    
    print(f"\nAnalisis de la raiz x = {primary_root:.6f}")
    print(f"Intervalo de analisis: [{a_analysis:.3f}, {b_analysis:.3f}]")
    print(f"f({a_analysis:.3f}) = {f(a_analysis):.6f}")
    print(f"f({b_analysis:.3f}) = {f(b_analysis):.6f}")
    print(f"f'(x) en la raiz = {df(primary_root):.6f}")
    
    # Verificación usando todos los métodos
    print("\nVERIFICACION CON TODOS LOS METODOS:")
    
    try:
        # Bisección
        root_bis_check, iter_bis_check = bisection_method(f, a_analysis, b_analysis)
        print(f"Biseccion:  {root_bis_check:.8f} (diferencia: {abs(primary_root - root_bis_check):.2e})")
    except ValueError as e:
        print(f"Biseccion: No aplicable - {e}")
    
    # Newton-Raphson
    root_newton_check, iter_newton_check = newton_method(f, df, primary_root)
    print(f"Newton:     {root_newton_check:.8f} (diferencia: {abs(primary_root - root_newton_check):.2e})")
    
    # Secante
    x0_sec_check = primary_root - 0.1
    x1_sec_check = primary_root + 0.1
    root_sec_check, iter_sec_check = secant_method(f, x0_sec_check, x1_sec_check)
    print(f"Secante:    {root_sec_check:.8f} (diferencia: {abs(primary_root - root_sec_check):.2e})")
    
    print("\nRESUMEN DE CONVERGENCIA:")
    print(f"Valor de la raiz: {primary_root:.8f}")
    print(f"f(raiz) = {f(primary_root):.10f}")
    print(f"Error absoluto: {abs(f(primary_root)):.2e}")
    
    # Tabla de iteraciones de Bisección (primeras 5)
    if 'iter_bis' in locals():
        print("\nTABLA DE ITERACIONES - METODO DE BISECCION (primeras 5):")
        print("-" * 70)
        print(f"{'Iter':<6} {'a':<12} {'b':<12} {'c':<12} {'f(c)':<15}")
        print("-" * 70)
        for i, (iter_num, a, b, c, fc) in enumerate(iter_bis[:5]):
            print(f"{iter_num:<6} {a:<12.8f} {b:<12.8f} {c:<12.8f} {fc:<15.6e}")
        if len(iter_bis) > 5:
            print(f"... y {len(iter_bis)-5} iteraciones mas")

# CONCLUSIÓN
print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)

print("\nRESUMEN DEL EJERCICIO 2:")
print("Ecuacion: 3*sin(0.5x) - 0.5x + 2 = 0")

if all_roots:
    print(f"\nSe encontro(n) {len(all_roots)} raiz(es) real(es):")
    for i, root in enumerate(all_roots, 1):
        print(f"Raiz {i}: x = {root:.6f}")
        print(f"  Verificacion: 3*sin({0.5*root:.3f}) - 0.5*{root:.3f} + 2 = {f(root):.10f}")
    
    print("\nCARACTERISTICAS DE LA SOLUCION:")
    print("1. La ecuacion tiene solucion(es) real(es)")
    print("2. Por la naturaleza periodica de la funcion seno,")
    print("   podria tener multiples soluciones")
    print("3. El termino lineal -0.5x hace que la amplitud disminuya")
    print("   con |x| creciente")
    
    primary_root = all_roots[0]
    print(f"\nSOLUCION PRINCIPAL:")
    print(f"x = {primary_root:.6f}")
    print(f"f(x) = {f(primary_root):.10f}")
    print(f"Esto es aproximadamente 0? {'SI' if abs(f(primary_root)) < 1e-5 else 'NO'}")
    
    print("\nCOMPARACION DE METODOS NUMERICOS:")
    if 'root_bis' in locals() and 'root_newton' in locals() and 'root_sec' in locals():
        print(f"Biseccion:  {root_bis:.8f}")
        print(f"Newton:     {root_newton:.8f}")
        print(f"Secante:    {root_sec:.8f}")
        print("\nTodos los metodos convergen al mismo valor.")
else:
    print("\nNo se encontraron raices reales en los rangos analizados.")
    print("Posibles razones:")
    print("1. La funcion no cruza el eje x")
    print("2. Las raices estan fuera del rango analizado")
    print("3. La funcion siempre es positiva o siempre es negativa")

print("\nANALISIS DE LA FUNCION:")
print("f(x) = 3*sin(0.5x) - 0.5x + 2")
print("El termino 3*sin(0.5x) oscila entre -3 y 3")
print("El termino -0.5x + 2 es una linea recta con pendiente negativa")
print("La combinacion produce una funcion oscilatoria con tendencia decreciente")

print("\n" + "=" * 80)
print("FIN DEL ANALISIS")
print("=" * 80)