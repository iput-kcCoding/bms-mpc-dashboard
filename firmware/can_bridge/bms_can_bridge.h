/*
 * CAN protocol of bms-mpc-dashboard, sender side.
 *
 * Plain C99 without dependencies: fill bms_scan_t from the driver of the cell
 * controller and pass a function that queues one classical CAN frame.
 * Python counterpart: src/bms_mpc_dashboard/can_protocol.py.
 */
#ifndef BMS_CAN_BRIDGE_H
#define BMS_CAN_BRIDGE_H

#include <stdbool.h>
#include <stdint.h>

#define BMS_CAN_BASE_ID 0x500u
#define BMS_CAN_VERSION 1u
#define BMS_MAX_CELLS 28u
#define BMS_MAX_TEMPERATURES 16u
#define BMS_INVALID INT16_MIN

enum {
    BMS_FAULT_CELL_OVER_VOLTAGE = 1u << 0,
    BMS_FAULT_CELL_UNDER_VOLTAGE = 1u << 1,
    BMS_FAULT_OVER_TEMPERATURE = 1u << 2,
    BMS_FAULT_OVER_CURRENT = 1u << 3,
    BMS_FAULT_AFE_COMMUNICATION = 1u << 4,
    BMS_FAULT_AFE_INTERNAL = 1u << 5,
    BMS_FAULT_OPEN_CELL_WIRE = 1u << 6,
    BMS_FAULT_CONTACTOR_OPEN = 1u << 7
};

typedef struct {
    uint32_t uptime_ms;                        /* time of the measurement */
    uint8_t n_cells;                           /* 1 to 28 */
    uint8_t n_temperatures;                    /* 1 to 16 */
    int16_t cell_voltage_200uV[BMS_MAX_CELLS]; /* 0.2 mV steps, or BMS_INVALID */
    int16_t temperature_dC[BMS_MAX_TEMPERATURES]; /* 0.1 degC, or BMS_INVALID */
    int32_t current_mA;                        /* positive on discharge */
    bool current_valid;                        /* false without a current sensor */
    uint32_t stack_voltage_mV;
    uint32_t balancing_mask;                   /* bit 0 is the first cell */
    uint16_t faults;                           /* BMS_FAULT_* */
} bms_scan_t;

/* Queue one frame with an 11-bit identifier and 8 bytes; true on success. */
typedef bool (*bms_can_send_t)(uint32_t id, const uint8_t data[8]);

/* Send one scan. Returns false for a bad size or when a frame was not queued. */
bool bms_can_send_scan(const bms_scan_t *scan, uint8_t counter, bms_can_send_t send);

#endif
