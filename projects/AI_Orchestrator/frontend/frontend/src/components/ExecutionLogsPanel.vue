<template>
  <div class="bg-[#0A0A0B] border border-outline-variant rounded-xl overflow-hidden column full-width min-h-[280px] log-card" style="min-width: 0">
    <!-- Header -->
    <div class="bg-surface-container-high px-4 py-2 border-b border-outline-variant flex items-center justify-between">
      <div class="flex items-center gap-2">
        <div class="flex gap-1.5">
          <div class="w-3 h-3 rounded-full bg-error/30 border border-error/50"></div>
          <div class="w-3 h-3 rounded-full bg-tertiary-container/30 border border-tertiary-container/50"></div>
          <div class="w-3 h-3 rounded-full bg-primary/30 border border-primary/50"></div>
        </div>
        <span class="ml-4 text-on-surface-variant uppercase" style="font-family: 'JetBrains Mono'; font-size: 11px; font-weight: 500; letter-spacing: 0.1em">
          Execution Logs
        </span>
      </div>
      <span class="text-primary" style="font-family: 'JetBrains Mono'; font-size: 11px; font-weight: 500; opacity: 0.6">
        session_id: {{ sessionId }}
      </span>
    </div>

    <!-- Logs Content — fills panel; capped internal scroll only for very long log lists -->
    <div class="log-panel col-grow p-3 space-y-2 overflow-y-auto">
      <div v-for="(log, index) in logs" :key="log.id" class="log-row">
        <span class="log-index text-on-surface-variant/30 select-none">{{ String(index + 1).padStart(3, '0') }}</span>
        <div class="log-content">
          <p v-if="log.level === 'CURRENT'" class="log-line text-primary animate-pulse">{{ log.message }}</p>
          <p v-else :class="['log-line', getLevelColor(log.level)]">
            <span class="font-bold">[{{ log.level }}]</span>
            <span class="text-on-surface log-message">{{ log.message }}</span>
          </p>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useOrchestrationStore } from 'stores/orchestration'

const orchestrationStore = useOrchestrationStore()
const logs = computed(() => orchestrationStore.logs)
const sessionId = computed(() => orchestrationStore.finalResponse.sessionId)

const getLevelColor = (level) => {
  if (level === 'INFO' || level === 'PLANNER') {
    return 'text-primary-container'
  }
  if (level === 'RETRIEVER') {
    return 'text-secondary-container'
  }
  return 'text-on-surface'
}
</script>

<style scoped>
.log-card {
  display: flex;
  flex-direction: column;
  max-height: 100%;
}

.log-panel {
  font-family: 'JetBrains Mono';
  font-size: 12px;
  line-height: 1.5;
  font-weight: 400;
  max-height: 500px;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
  scrollbar-width: thin;
}

.log-row {
  display: flex;
  gap: 12px;
  width: 100%;
  min-width: 0;
  align-items: flex-start;
}

.log-index {
  width: 40px;
  flex-shrink: 0;
}

.log-content {
  flex: 1 1 auto;
  min-width: 0;
}

.log-line {
  margin: 0;
  display: block;
  white-space: pre-line;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.log-message {
  white-space: pre-line;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.animate-pulse {
  animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}

@keyframes pulse {
  0%,
  100% {
    opacity: 1;
  }
  50% {
    opacity: 0.5;
  }
}
</style>
