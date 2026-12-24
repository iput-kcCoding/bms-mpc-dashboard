from bms_mpc_dashboard.session import DashboardSession, SessionConfig

session = DashboardSession(SessionConfig(scenario="fast_charge"))
for _ in range(60):  # 60 steps of 10 s
    record = session.loop.step()

print(f"SOC {100 * record['SOC estimates'].mean():.1f}%")
print(f"Current {record['Current [A]']:.1f} A")
session.to_dataframe().to_csv("fast_charge_log.csv", index=False)
