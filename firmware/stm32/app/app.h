#ifndef APP_H
#define APP_H

void app_init(void);

/* 主循环里反复调用：状态机 + 串口解析 + 指示灯 */
void app_task(void);

/* 中断里调用：置位触发标志 */
void app_trigger_from_isr(void);

#endif /* APP_H */
